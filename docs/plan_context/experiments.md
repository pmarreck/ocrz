# Experiment program (2026-10-23)

SCS's direction: every statistically significant fraction of a percent now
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

## Layout: tables and word spacing (2026-10-23, afternoon)

Each step measured against the one before, same model (ft-expanded):

| Change | UNLV | NOD | Notes |
|---|---|---|---|
| Tables read line by line across their cells (`isRowTable`: at least two blank bands cross the gutter, and 70% of each side's blank bands are such bands) | 6.477% -> 5.373% (-1.104, p 0.0001) | +0.033 (p 0.49) | doe3 9.60% -> 7.42% |
| ...unless a side is narrower than two line heights (a frame or rule, NOD page e046) | 5.376% | back to +0.015 vs before tables (p 0.06) | |
| Gutters wider than 2.5 measured word spaces (median of the blank runs wider than twice the median run, inside text lines) | 4.725% (-0.651, p 0.0001) | +0.007 (p 0.93) | bus 5.71% -> 3.75%, doe3 7.43% -> 6.57% |

What remains on UNLV doe3 pages without tables (3.03% vs Tesseract 1.82%) is
recognition, not layout: letters +3,487 edits over Tesseract, punctuation
+2,131, digits +1,884, omissions +1,811, spacing +1,372, insertions +938,
case +772, diacritics +494 (accents added to English). Many are on computer
printouts: rows of `!`, `*` and `~`, column-aligned figures, `8` read as `0`.

## IMPACT/BHL antiqua books (FineBooks copy, CC-BY 3.0)

2,165 pages from six natural-history books, 1708-1913 (English, French,
German, Latin), 3,206,662 characters on pages with text; read as whole pages
(Tesseract with eng+fra+deu). Layout as of 75ec2ad:

| Book | ft-expanded | Tesseract best |
|---|---|---|
| Birds of Great Britain (English) | 4.741% | 3.400% |
| Conchologia Iconica (English and Latin, two columns) | 52.801% | 9.773% |
| Das Chitinskelett (German) | 3.819% | 3.557% |
| Histoire naturelle (French) | 2.647% | 3.045% |
| Piscium querelae (Latin, 1708) | 17.327% | 14.692% |
| Trudy (Russian journal, French and German text) | 7.946% | 8.179% |
| All | 19.532% | 6.644% |

The Conchologia pages set two columns between a centered title and a
centered date line, both crossing the gutter, so no split shows the gutter
and the columns are read across as one.

## Shared-machine limits

Build-budget runs at most two jobs machine-wide, and every job shares one
agentbuilds slice with a 25.8 GB memory.high. When another project's build
pushed the slice over it, the kernel throttled every job in the slice; the
scaling-sweep run sw-a12 fell from about 900 to 22 lines/s
(`__mem_cgroup_handle_over_high`) and was stopped, to be rerun.

## Layout: specks out of the line crops, dust in gutters, gutter width (2026-10-23, evening)

| Build | UNLV | BHL | NOD | Change |
|---|---|---|---|---|
| lay4 (word-space gutter x2.5) | 4.725% | 24.297% | 1.320% | |
| lay5: `despeckle` paints erased specks as paper before deskew, layout and line crops | 4.577% (-0.148, p 0.087) | 24.295% | 1.329% (+0.009, n.s.) | NOD salt-and-pepper 26.46% -> 3.20%; UNLV bus 3.75% -> 2.43% |
| lay6a: a gap column may hold max(2, height/100) ink pixels (dust) | 4.272% | 22.778% | 1.305% (-0.024, p 0.23) | |
| lay6b: gutter minimum 1.7 word spaces instead of 2.5 | 4.331% (+0.059, p 0.08) | 20.287% (-2.491, p 0.0001) | 1.305% (0.000) | kept |

At 2.5 word spaces the gutter minimum exceeded real gutters on justified
book pages (BHL Conchologia 53.1% -> 68.1%, Trudy 7.97% -> 8.96% when it was
introduced); 1.7 keeps most of the typewriter gain. UNLV by set at lay6b:
bus 2.435%, doe3 6.067%, mag 3.193%, news 1.849% (Tesseract best: 1.035%,
3.117%, 1.915%, 1.543%).

BHL at lay6b by book: Birds 4.654%, Conchologia 56.356%, Chitinskelett
3.411%, Histoire naturelle 2.667%, Piscium 17.586%, Trudy 6.909% (Tesseract
best: 3.400%, 9.773%, 3.557%, 3.045%, 14.692%, 8.179%). Conchologia remains
the outlier.

Final gutter rule (lay8): a gutter must exceed 1.7 measured word spaces, and
2.0 when text flanks it over fewer than six lines (a fixed-pitch double space
is about 1.9 word spaces, and chance alignments of them span few lines). A
flat 2.0 cost BHL 2.0 points (22.307% vs 20.287%) for 0.03 on UNLV. Against
lay6b: UNLV 4.313% (-0.018, p 0.014), BHL 20.222% (-0.065, p 0.066), NOD
1.295% (-0.010, n.s.).

Conchologia text pages (283 pages) still score 55.95% (Tesseract 8.69%),
about 440,000 excess edits; plates (158 pages) add 12,815 edits, Tesseract
11,702. Next: trace page 0571, whose gutter (x 1190-1240, at most 35 ink
pixels per 10-pixel band over 2,250 rows) should now qualify.

## Layout: faint column rules (lay10)

Conchologia's gutters carry a light, broken column rule that rule removal
misses: the ink mask holds it as a band about 10 pixels wide (up to 111 ink
pixels in one column over 2,319 rows), splitting a 50-pixel gutter into
halves of 18 and 21 pixels, each under the 28-pixel minimum. widestGap now
bridges an inked band no wider than 2/5 of a line height when empty runs of
at least a third of a line height lie on both sides, the region holds three
or more text bands, and the band's ink runs down at least 60% of the region
(a punctuation mark between aligned word spaces does not, NOD page h037).

| | UNLV | BHL | NOD |
|---|---|---|---|
| lay8 | 4.313% | 20.222% | 1.295% |
| lay9 (bridge without the extent check) | 4.371% | 13.842% | 1.325% |
| lay10 (bridge with the extent check) | 4.366% (+0.053, p 0.02) | 15.434% (-4.788, p 0.0001) | 1.312% (+0.017, p 0.91) |

lay10 Conchologia 40.154% (Tesseract 9.773%). The UNLV cost is mostly one
densely ruled table (doe3 5373_008, +879 edits): its bridged rules now cut
columns that are read down instead of across. Ruled tables without blank row
bands need their own table test.

## Tapuscorpus and loose line crops (2026-10-23, late)

Tapuscorpus (HTR-United, CC-BY 4.0): 154 pages of French typewritten
documents, 1896-1984, as eScriptorium ALTO; 4,329 typewritten and printed
lines (handwritten lines skipped), read line by line from their ALTO boxes
(ocrz read-line with the LM; Tesseract best, fra, --psm 7). Underline `_`
and superscript `^` word markers are removed from the truth.

| | CER | Time (64 processes) |
|---|---|---|
| ocrz ft-expanded, before | 16.498% | 15 s |
| Tesseract 5.5.3 best | 11.758% | 44 s |
| ocrz with blank rows trimmed from single-line input | 10.912% (-5.586, p 0.0001) | |

The ALTO boxes often hold as much blank paper as text: on one line the
letters are 12 pixels tall in a 38-pixel box, and scaled whole to the
32-pixel model height they shrank to a third of it. `trimBlankRows` keeps the
rows from the first to the last holding ink (darker than halfway from paper
to the darkest pixel, allowing max(1, width/500) noise pixels per row).
Applied to page reading too, it cost 0.04-0.09 points on UNLV, BHL and NOD
(layout boxes keep a margin the model expects), so only `lineLogits`, the
single-line entry point, trims; page reading is unchanged (0 pages differ).
BnL validation lines: -0.002 (n.s.).

Faint-rule width (lay11): bridging bands up to half a line height instead of
2/5 gave BHL 15.311% (-0.123, p 0.019); UNLV and NOD unchanged.

## Decoder: punctuation inside numbers (2026-10-24)

Book-trained character statistics favor plain digit runs, so the language
model deleted marks the image showed: Tapuscorpus `62.35.528` read
`62.35528`, `62-35` read `6235`, `6.7.62` read `67.62`. Three versions,
each A/B against HEAD 7a51c8d with ft-expanded (paired, 10,000 resamples):

| Version | Tapuscorpus | UNLV | BHL | BnL | NOD |
|---|---|---|---|---|---|
| separator after a digit scores 0 | -0.002 (n.s.) | -0.019 (p 0.0003) | +0.009 (p 0.0001) | +0.005 (n.s.) | -0.001 (n.s.) |
| ...and the digit after it scores 0 | not run | | | | |
| separator costs the likeliest digit; next digit scored as if the separator were absent | -0.025 (p 0.0002) | -0.066 (p 0.0001) | +0.008 (p 0.0001) | -0.010 (n.s.) | 0.000 (n.s.) |

The first version kept the marks but then split the number (`62. 35`),
because text puts a space after a dot far more often than a digit. A zero
score is also a bonus, since every other character pays a negative log
probability: BHL `6 r.` (rubles) became `6.`. The kept rule makes the model
indifferent between `62.35` and `6235` while the mark still pays like a
character. The remaining BHL cost (549 edits worse, 300 better, of 3.2 M
characters) is mostly letters read as digits before a dot (`B.` -> `1.`),
which the old dislike of digit-dot had suppressed. Net: about 1,950 fewer
UNLV errors and 37 fewer on Tapuscorpus against about 256 more on BHL.

## Decoder: straight and typographic quotes (2026-10-24)

Tapuscorpus truth has 1,633 straight quotes and apostrophes (typewriters
have no others) and 42 typographic ones. With the language model the reader
produced 1 straight and 1,112 typographic; without it, 458 and 747. The book
model overruled nearly every straight quote. A quote now scores the summed
probability of its family (' ‘ ’ or " “ ”), and the context the model sees
has straight quotes folded to the forms book text uses, so the image picks
the form and the model still predicts what follows. A/B against 108d08f:
Tapuscorpus 10.888% -> 10.582% (-0.305, p 0.0001), UNLV -0.010 (p 0.0001),
BnL -0.005 and NOD +0.002 (n.s.), BHL +0.001 (p 0.005, about 32 characters).
Readings now hold 482 straight and 698 typographic quotes, close to the
recognizer's own split: the rest needs typewriter training lines with
straight quotes.

## UNLV scored as the ISRI accuracy tool scores it (2026-10-24)

UNLV ground truth marks unreadable characters with `~` (doe3 alone has 23,925).
The ISRI toolkit (ocreval `accuracy.c`, `sync.c`) never aligns a `~`, leaves it
out of the character count, and scores each unmatched segment as
max(characters, max(0, generated - wildcards)): a `~` absorbs one OCR character
or none at no cost. `ocrz score --wildcard '~'` (C ABI
`ocrz_character_score_wildcard`) implements this as an edit distance with a
free substitution and deletion for the reference wildcard; tests check it
against a recursive oracle and against that segment rule. Rescored readings
(f29d420 decoder, ft-expanded; Tesseract best, `--psm 6`):

| Set | ocrz | Tesseract best |
|---|---|---|
| bus | 2.214% | 0.862% |
| doe3 | 4.465% | 1.532% |
| mag | 2.728% | 1.452% |
| news | 1.637% | 1.343% |
| all | 3.357% (was 4.292%) | 1.409% (was 2.362%) |

The wildcards inflated both systems' errors; the relative gap widens to 2.4x,
and doe3 (typewritten government reports) holds most of it.

## Full-length 1.5x model (full-a13, 2026-10-24)

Architecture 13 (1.5x width) trained from scratch for 16,500 steps with the
sweep's data and options (batch 800, one GPU; 00:32 to 02:57). Read with the
f29d420 decoder against ft-expanded, paired:

| Set | ft-expanded | full-a13 | Change | p |
|---|---|---|---|---|
| Tapuscorpus | 10.582% | 8.792% | -1.790 | 0.0001 |
| BnL validation | 2.159% | 1.830% | -0.329 | 0.0001 |
| UNLV (ISRI scoring) | 3.357% | 3.258% | -0.098 | 0.025 |
| BHL | 15.320% | 15.137% | -0.183 | 0.0001 |
| NOD | 1.314% | 1.320% | +0.006 | 0.99 |

Costs: model file 8.8 MB against 4.0 MB; Tapuscorpus read in 26 s against
about 17 s at 64 parallel jobs (roughly 1.5x slower). Tapuscorpus is now
well ahead of Tesseract best (11.76%). A per-line speed comparison with
Tesseract at matched threads is still owed.

## Layout: narrow numeric tables (lay15, lay16; parked on wip/narrow-tables)

doe3's excess over Tesseract sits on 53 of 785 pages (two thirds of 42,786
edits). The largest group is single-spaced tables of narrow figures read
column by column (5095_019: 878 edits against Tesseract's 7); others are
letter-spaced headings split into fragments and language-model babble on
unreadable figure tables (2093_061). gutterQualifies judged a table by the
width of each whole side, so a gutter between two groups of narrow columns
qualified. lay15 measured the column beside the gutter instead; lay16 used
both. UNLV (ISRI scoring) -0.058 points, p 0.52, BHL -0.032 (n.s.), NOD flat:
5095_019 and 5830_049 improve by 600-700 edits each, but 5117_023 (+1,689)
and 1717_086 (+870) regress, because disqualifying the widest gap moves the
cut to the next qualifying gap, which isRowTable rejects. Not adopted. The
ocrz-layout tool had been deskewing without despeckling, so it showed a
layout read-page never uses; fixed alongside.

## Line speed against Tesseract (rough, 2026-10-24 04:00)

200 Tapuscorpus lines (every 21st), one process per line, single-threaded
(ocrz `--threads 1` with the public LM; Tesseract `OMP_THREAD_LIMIT=1 --psm 7
-l fra`), so startup and model loading count. A GPU training job shared the
CPU, so these are approximate, not a profiling-grade benchmark.

| Engine | 200 lines | Per line | Tapuscorpus CER |
|---|---|---|---|
| ocrz ft-expanded (4.0 MB) | 15.2 s | 76 ms | 10.58% |
| ocrz full-a13 (8.8 MB) | 21.2 s | 106 ms | 8.79% |
| Tesseract tessdata_best fra | 25.6 s | 128 ms | 11.76% |
| Tesseract default fra | 63.7 s | 318 ms | not measured |

Combination screen (real_fraction 0.5 + neighbor_lines 0.7) against matched
controls: BnL -0.19 (seed 32, p 0.0001), NOD -0.01 and -0.02 (n.s.); no
better than real_fraction 0.5 alone (+0.024, n.s.), so the neighbor gain did
not survive combination.

## Q8 weight storage (2026-10-24)

Every block of 32 parameters stored as int8 codes with one f32 scale
(largest magnitude / 127, as llama.cpp's Q8_0). Measured first as a round
trip (quantize, dequantize, write an ordinary f32 file) on full-a13 against
the f32 model, paired: Tapuscorpus +0.007 (p 0.73), BnL -0.012 (p 0.13), NOD
+0.008 (p 0.56), UNLV -0.009 (p 0.17), BHL -0.014 (p 0.018): no cost. Model
file format version 2 stores it (weights.encodeQ8; decode reads both
versions), and `ocrz-quantize` converts a file: full-a13 8.8 MB -> 2.48 MB,
reading 200 sample lines identically to the evaluated round trip. Inference
still runs in f32 after loading, so speed is unchanged; int8 arithmetic is a
separate step.

## Typewriter faces keep straight quotes (ea1c616): two matched seed pairs

Fine-tunes from ft-expanded with the new sampler against the f29d420 trainer,
same seed and evaluation binary:

| Seed | Tapuscorpus | BnL | NOD |
|---|---|---|---|
| 31 | -0.281 (p 0.0001) | -0.010 (n.s.) | +0.062 (p 0.0001) |
| 32 | -0.348 (p 0.0001) | +0.010 (n.s.) | +0.042 (p 0.08) |

Straight quotes in Tapuscorpus readings roughly double (490 -> 955, 428 ->
898). The NOD cost is one page in both seeds: h011, an eight-line errata
list, where one line moves from first to near-last (+132, +144 edits). Line
order should not depend on the recognizer, so that is its own question; the
sampler change stays.

## Reading order of lines read in both polarities (2026-10-24)

Pages dark enough are read twice, as printed and inverted, and of each line
read twice the surer reading is kept. Kept negative-pass lines were written
after every positive line, so a line whose inverted reading won moved to the
end (NOD h011, the page behind the typewriter-quote screen's NOD cost). A
negative-pass line now takes the place of the positive line that is the same
box (IoU >= 0.5); one that merely lies inside a larger positive box (a dark
panel read as one block, UNLV mag 8025_067) still follows the positive lines.
Against f29d420 with ft-expanded: UNLV (ISRI scoring) -0.046 (p 0.029; 16
pages, 1,566 edits better, 227 worse), NOD h011 -156 edits, BHL unchanged.

## Layout: dashed rules are not text lines (2026-10-24)

A typed or dot-matrix rule of dashes survives rule removal (its dashes are
uneven) and became a line: UNLV doe3 2093_061 read 200 characters of
language-model babble from one ("ghe age a me e me ni e ..."). A band under
0.4 line heights whose densest row's ink runs average at least 1.5 band
heights (dashes run along a row; letters cross it in strokes) is now dropped.
Against the previous commit: UNLV 2 pages, 720 edits better, none worse;
NOD 2 pages, 5 better; BHL 29 pages, 91 better and 15 worse (p 0.005).

## Layout: the heading split takes the most column text (2026-10-24)

When a heading or caption crosses the gutter part way down, the region has
no gutter and headingSplit looks for a row gap that frees one. It took the
first gap with a gutter on either side, and on two columns with aligned
leading that was after the first line or two; applied again below, it read
the columns interleaved a line or two at a time (BHL Conchologia). It now
takes the lowest gap with columns above it, else the first with columns
below it (a heading over them). Against the previous commit: BHL 15.318% ->
13.464% (-1.853, p 0.0001; Conchologia 39.76% -> 33.45%), NOD -0.013 (n.s.),
UNLV unchanged; page-set reading time unchanged (394 s).

## Layout: a column rule left in fragments still bridges (2026-10-24)

Rule removal leaves Conchologia's faint gutter rule as specks in scattered
columns (page 0326: 1204, 1207, 1209-1211 and 1214, with empty columns
between). The bridge in widestGap ended the rule at its first empty column,
so the clear strips beside it (22 and 23 px) were each narrower than the
column gap and the columns were read as merged lines. The rule now ends at
the last inked column within maxRuleWidth. Against the heading-split commit:
BHL 13.464% -> 9.270% (-4.194, p 0.0001; Conchologia 33.45% -> 19.40%),
UNLV +0.009 and NOD +0.002 (n.s.), reading time unchanged. BHL started the
night at 15.31% against Tesseract best's 6.64%.

## 1.5x model with half real lines (sw-a13-combo, sweep profile)

Architecture 13 from scratch, 6,000 steps, real_fraction 0.5 and
neighbor_lines 0.7, against sw-a13 (same profile without them): BnL 2.255%
-> 1.758% (-0.497, p 0.0001) but NOD 1.192% -> 1.478% (+0.287, p 0.011). The
real lines are from the BnL collection the validation set comes from, so the
BnL gain is partly in-domain; the NOD loss says the general model gets
worse. Not adopted for the general model; a domain-tuned variant is an
option if a BnL-like target matters.

## Binarization: Sauvola k 0.34 -> 0.2 (2026-10-24)

Conchologia 0084's text is around gray 175 on paper around 230. With Sauvola
k 0.34 (set when Sauvola replaced Otsu, checked then on one stain fixture
and one clean page) the threshold there fell near 157, so the faint left
column's ink counted as paper and each line lost its first words. Against
the fragmented-rule commit, ft-expanded, paired:

| k | BHL | UNLV (ISRI) | NOD |
|---|---|---|---|
| 0.2 vs 0.34 | -0.920 (p 0.0004) | -0.084 (p 0.19) | -0.028 (n.s.) |
| 0.15 vs 0.2 | -0.195 (p 0.40) | +0.008 | +0.025 |
| 0.25 vs 0.2 | +0.473 (p 0.053) | +0.047 | -0.014 |

0.2 kept: BHL 9.270% -> 8.350% (Conchologia 19.40% -> 16.55%), UNLV 3.212%.
Page-set reading took 436 s against 393 s (more ink, more lines found).

## Screen: monospace fonts weighted 3 (mono3)

Fine-tunes with --font-weight monospace=3 against tw-s31/tw-s32 (same
trainer): seed 31 Tapuscorpus -0.061 (n.s.), BnL -0.065, NOD -0.049; seed 32
Tapuscorpus +0.024, BnL +0.065, NOD -0.029. Does not replicate; not adopted.

## Layout: lines twice the pitch are cut (2026-10-24)

Italic long s and f cross the gap between two lines (BHL Piscium Querelae
0042), so its lowest row keeps more ink than the band's valley threshold
(0.3 of the band's median row, pulled low by every sparse row in a column
band) and two lines were read as one. After layout, with at least four
lines, a box over 1.6 times the median line height is cut at its lowest row
in its middle half when that row has at most half the ink of the densest row
on each side and each side has a run of dense rows at least half a line
height (a cut through tall capitals leaves short serif and bar runs; NOD
d015's "THE CHILD OF THE" was split by the first version). Against k 0.2:
UNLV -0.039 (p 0.0002; 1,240 edits better, 97 worse), BHL -0.046 (p 0.001;
Piscium 17.96% -> about 15.6%), NOD +0.009 (p 0.03; 42 edits on 6 pages,
mostly noise lines, one line split under a decorated initial).

## Screen: letter-spaced titles at 0.03 (lsp, cfff265 trainer)

Against tw-s31/tw-s32 (same sampler otherwise): seed 31 Tapuscorpus +0.034
(n.s.), BnL -0.079 (p 0.002), NOD -0.057 (p 0.044); seed 32 Tapuscorpus
+0.108 (p 0.041), BnL -0.070 (p 0.020), NOD -0.129 (p 0.0003). Its target
missed: Tapuscorpus spacing edits rose (755 -> 790, 716 -> 778). The BnL and
NOD gains replicate, perhaps from more varied spacing in training. Left at
its default 0 pending a lower rate or a version that keeps word spaces.

## Layout: a gutter that drifts down the page

BHL Conchologia 0014 read as the top of each column, then the bottom of
each. Residual skew moves both columns about 20 px right down the page, so
no straight gutter crosses the whole body and the heading split cut where the
upper part alone showed one. When both sides of that cut have columns whose
gutters overlap, each column is now read down both parts before the next.
Against the previous layout (ft-expanded, paired): BHL 8.304% -> 7.199%
(-1.105, 95% CI -1.499 to -0.742, p 0.0001; Conchologia 16.6% -> 12.9%),
UNLV (ISRI) +0.006 (CI 0.001 to 0.013, p 0.01; 15 zones, worst doe3
5680_016 +73: a table's label column now reads down past its rows), NOD
unchanged. Guards tried for the table case (no gutter inside each part;
isRowTable on either part) did not change that zone.

## Typewriter straight quotes on the 1.5x model (fa13-tw vs fa13-ctl)

2,000-step fine-tunes of full-a13 (16,500 -> 18,500 steps, seed 31), the
ea1c616 sampler against the f29d420 one: Tapuscorpus 8.985% -> 8.689%
(-0.296, 95% CI -0.354 to -0.235, p 0.0001), BnL +0.012 (n.s.), NOD -0.040
(n.s.). The gain seen on ft-expanded replicates at 1.5x. The control fine-tune
itself ends worse on Tapuscorpus than full-a13 (8.792%).

## Layout: gutters that lean, run-heads over the gutter, faint rule fragments

BHL Conchologia pages are curled: on 0152 the left column's lines tilt 0.67
degrees and the right column's are level (measured on the scan), so after the
best rotation the gutter still leans and is too narrow straight down. Changes,
measured together against the drifting-gutter layout (ft-expanded, paired):
deskew also shears rows by whole pixels (up to 1.5 degrees, 0.05 steps) to
widen the widest gutter by at least 4 px; a short centered line across the
gutter above the columns is cut off before them (a running head whose word
space falls on the gutter); rule bridging also runs in blocks taller than 8
line heights (columns at different line pitch leave few rows blank across),
and also bridges ink bands at most 3 px wide and specks under a line height
of pixels (what binarization keeps of a faint rule; Conchologia 0547 lost 7
lines to one).

BHL 7.199% -> 6.688% (-0.512, 95% CI -0.875 to -0.173, p 0.003; 444 pages
differ), UNLV (ISRI) +0.007 (n.s.), NOD +0.011 (n.s.). Intermediate runs:
shear and run-heads alone BHL -0.039 (the run-head rule then also fired on a
footer and cost 0627 its gutter, so it applies above the columns only), plus
the top-only rule -0.191, plus 4-px specks -0.261. Cost: read-page on 0152
single-threaded 1,591/1,616 ms -> 1,757/1,751 ms (+9%, two runs each, not a
profiled benchmark). Without the shear (same layout rules): BHL -0.353 (p
0.010) against the drifting-gutter layout; the shear adds -0.159 (95% CI -0.401
to 0.062, p 0.18, 222 pages differ), UNLV -0.002, NOD unchanged. Kept for now;
its gain is not yet shown beyond noise.

## Screen: real_fraction 0.3 on the 1.5x model (fa13-rf3 vs fa13-tw)

2,000-step fine-tunes of full-a13 with the typewriter-quote sampler, 30% real
BnL training lines instead of 10%. Seed 31: Tapuscorpus -0.169 (p 0.0001), BnL
-0.062 (p 0.064), NOD +0.095 (p 0.076). Seed 32: Tapuscorpus -0.023 (n.s.),
BnL -0.098 (p 0.0003), NOD +0.070 (n.s.). As with 0.5 at 1.5x, the in-domain
BnL gain comes with a NOD cost on both seeds. Not adopted.

## Tried: reading columns through a blank band across both (rejected)

BHL Conchologia 0175 reads as the top of each column, then the bottom of
each: species breaks in both columns line up into a blank band wider than a
block gap, and the row cut wins over a narrow gutter. Applying the drifting-
gutter rule to that row cut (columns with overlapping gutters on both sides
are read down both parts): BHL -0.011 (n.s., 20 pages differ), UNLV +0.047
(95% CI 0.010 to 0.096, p 0.0001; doe3 1164_010 +435, 6575_080 +337,
6415_046 +257: stacked sections that should read in order), NOD unchanged.
Reverted; a blank band alone does not tell continued columns from stacked
sections.
Timed in place on Conchologia 0152, 0014 and 0547 (ocrz-layout, one thread):
skew estimate 28-34 ms, rotation 3-82 ms, lean search 13-49 ms, row shift
13 ms; the shear is 26-62 ms of a 1.6-1.8 s read-page, so most of the +9%
measured end to end came from the changed layout (other lines recognized) and
noise.

## Layout: text columns whose few breaks line up are not a table

BHL Conchologia 0127 (3,121 edits, Tesseract 521) was read across as a table
with wide cells: each column's only blank bands are breaks between species at
the same heights in both columns. Row blocks averaging more than 12 line
heights now rule a table out, but only when both sides are plain text: no
gutter of their own and ink in at least 90% of slices half a line height
across. Versions: the row limit alone cost UNLV +0.244 (p 0.0004; doe3
5117_023, a gravity survey, +1,792); with the side-gutter test UNLV +0.013
(5673_020, station descriptions beside narrow figure columns, +352); with the
ink test UNLV and NOD unchanged, BHL -0.089 (3 pages, all better: 0127
-2,848).

## Screen: letter-spaced titles at 0.03 on the 1.5x model (fa13-lsp vs fa13-tw)

Seed 31: Tapuscorpus +0.046 (n.s.), BnL -0.007 (n.s.), NOD -0.066 (n.s.).
Seed 32: Tapuscorpus -0.074 (p 0.11), BnL -0.024 (n.s.), NOD -0.108 (95% CI
-0.253 to -0.023, p 0.0014). Tapuscorpus spacing-only lines (seed 31): spaces
inside words 246 -> 210, dropped between words 172 -> 229. As at 1x, NOD
improves on both seeds; a candidate for the combined run.

## BHL is scored with small capitals kept (evaluation convention)

The BHL IMPACT transcriptions write small capitals as capitals ("THE LITTLE
BUNTING", "ONE specimen"); NOD's answer keys lowercase them. BHL had been read
with --small-caps lower. With keep (the library default) at c44980e:
BHL 6.599% -> 5.599% (-1.000, p 0.0001; Conchologia 8.15%, Birds 3.76%,
Piscium 15.61%, Histoire 2.31%, Daschitin 3.31%, Trudy 6.32%); NOD with keep
would be 1.262% -> 1.532% (+0.270, p 0.0001), so NOD stays on lower. No engine
change: this is the convention each collection's ground truth uses. BHL
numbers before this entry are with lower. Tesseract best on BHL: 6.64%
(Conchologia 9.77%, Birds 3.40%, Piscium 14.69%).

BHL is a tuning set: its worst pages were inspected and layout rules written
for them, and this scoring convention was chosen on it. The 5.60% vs 6.64%
comparison is therefore a tuning-set figure. The UNLV holdout is modern print
and cannot confirm it; an old-book holdout is needed first
(docs/plan_context/holdout.md).

## Screen: typewriter strikes on half the monospaced lines (fa13-strk vs fa13-tw)

Seed 31: Tapuscorpus -0.053 (p 0.086), BnL -0.007, NOD +0.024 (n.s.). Seed 32:
Tapuscorpus +0.023, BnL +0.034 (p 0.091), NOD -0.031 (p 0.039). Spaces inside
words on Tapuscorpus spacing-only lines fall slightly on both seeds (246 -> 226,
254 -> 221). No consistent effect at 0.5; not adopted. A page-level UNLV doe3
check of fa13-strk is still open.

## Decoder: lattice beam sweep, and phantom one-letter words in gaps

LM decoding inserts one-letter words into wide blank stretches (UNLV doe3
1124_039 "205 a 3.3 e a 3.0" for "205 3.3 3.0"; best path is clean, and lower
LM weight or insertion bonus does not remove them): each blank frame keeps a
trace of a letter within the 5-nat lattice beam, and summed over many frames
the trace wins. Lattice beam against 5 (ft-expanded, paired, df16fb2):

| Set | beam 3 | beam 2 |
|---|---|---|
| BnL lines | -0.094 (p 0.0003) | -0.120 (p 0.0008) |
| NOD | -0.020 (p 0.005) | -0.021 (p 0.064) |
| UNLV (ISRI) | -0.061 (p 0.0001) | -0.120 (p 0.0001) |
| BHL | -0.190 (p 0.0001) | -0.286 (p 0.0001) |
| Tapuscorpus | +0.104 (p 0.006) | +0.297 (p 0.0001) |

Typewritten lines lose alternatives the LM uses to fix misreads, so the beam
stays 5 and a tighter beam applies only inside runs of blank or space frames
(lattice.Gap); sweep of the run length pending.

Gap pruning (lattice.Gap, beam 2 inside runs of at least K blank or space
frames, beam 5 elsewhere) against no gap rule, same sets:

| Set | K 6 | K 10 | K 16 |
|---|---|---|---|
| BnL lines | +0.002 | -0.002 | 0.000 (0 lines differ) |
| NOD | -0.023 | -0.031 | -0.033 (p 0.0001) |
| UNLV (ISRI) | -0.186 | -0.189 | -0.188 (p 0.0001) |
| BHL | -0.053 | -0.050 | -0.048 (p 0.0001) |
| Tapuscorpus | +0.075 (p 0.001) | +0.015 | -0.001 (23 lines differ) |

K = 16 adopted: the UNLV gain without the typewritten-line cost.

## Screen: ae/oe ligatures on 10% of book lines (fa13-lig vs fa13-tw)

Seed 31: Tapuscorpus +0.005, BnL +0.031, NOD +0.029 (all n.s.), BHL 0.000.
Seed 32: Tapuscorpus +0.107 (p 0.007), BnL -0.029, NOD -0.041 (n.s.), BHL
-0.033 (p 0.0001). Ligatures read on BHL do not move (truth æ 981, œ 848,
Æ 230; controls 893/297/46 and 978/297/49, ligature runs 896/296/46 and
1003/301/45). Æ is mostly in small-capital headings, which the option rarely
draws in capitals. Not adopted at 0.1.

## Diagnostic: tuning UNLV zones slightly blurred before reading

Why ocrz trails Tesseract on modern print: if the recognizer were trained on
too few black-and-white (bilevel) lines, softening the bilevel UNLV scans
would help. Each tuning zone was blurred (Gaussian sigma 0.7) and read with
the gap-pruning build, ft-expanded and the public LM, ISRI wildcard scoring:

| Set | Change (points) |
|---|---|
| bus | -0.179 (p 0.0002) |
| doe3 | -0.015 |
| mag | -0.193 (p 0.17) |
| news | -0.061 (p 0.09) |
| all | -0.081 (CI -0.207 to 0.051, p 0.24) |

All sets: 2.997% -> 2.917%. A weak sign only, significant on bus alone;
it suggests rather than shows a bilevel mismatch (training draws bilevel at
0.25). Candidate screen: profile.bilevel 0.5.

## Diagnostic: ocrz reading the lines Tesseract finds (tuning UNLV)

To split the modern-print gap into line finding and recognition, every
tuning UNLV zone was read by Tesseract best (eng, psm 6) for its hOCR line
boxes only, and ocrz (gap-pruning build, ft-expanded, public LM) read each
box (padded 4 px) with read-line. ISRI wildcard scoring, 1,385 pages:

| Set | ocrz, own lines | ocrz, Tesseract's lines | Tesseract |
|---|---|---|---|
| bus | 2.039% | 1.692% | 0.862% |
| doe3 | 3.945% | 4.321% | 1.532% |
| mag | 2.502% | 2.128% | 1.452% |
| news | 1.459% | 1.663% | 1.343% |
| all | 2.997% | 3.097% | 1.409% |

Tesseract's lines are no better for ocrz overall (+0.099, CI -0.202 to
0.392, p 0.51), and ocrz on them still trails Tesseract by 1.69 points (CI
1.44 to 1.96). The gap is recognition. doe3 (typewritten reports) is most
of it; on bus and mag, Tesseract's boxes help ocrz by about 0.35 points,
so line finding is a smaller second cause there.

## Screen: blackletter fonts at weight 1 instead of 2 (fa13-bl1 vs fa13-tw)

Fewer blackletter lines, in case they crowd out modern print. Against the
same-seed controls:

| Set | Seed 31 | Seed 32 |
|---|---|---|
| BnL lines | +0.010 (p 0.81) | +0.036 (p 0.20) |
| NOD | -0.032 (p 0.68) | -0.071 (p 0.017) |
| Tapuscorpus | +0.114 (p 0.0095) | +0.145 (p 0.0004) |

Typewritten lines get worse on both seeds; not adopted.

Error classes on doe3 (785 pages, no wildcard, CER points; tools/error-breakdown):

| Class | Tesseract | ocrz on Tesseract's lines | ocrz, own lines |
|---|---|---|---|
| garbled | 1.01 | 1.45 | 1.71 |
| punctuation | 0.87 | 1.35 | 1.04 |
| letters | 0.39 | 0.99 | 0.68 |
| digits | 0.54 | 0.81 | 0.84 |
| insertion | 0.05 | 0.64 | 0.13 |
| omission | 0.19 | 0.17 | 0.48 |
| case | 0.03 | 0.12 | 0.09 |
| all | 3.12 | 5.86 | 5.49 |

The insertions on Tesseract's lines are mostly the diagnostic itself:
read-line has no confidence rejection, so figures inside Tesseract's boxes
became text (read-page drops lines below confidence 0.6). The rest point at
the recognizer: thin marks dropped or swapped (l, i, ".", ",", "-" lost;
"," read as "."), capitals read as lowercase (W->w, S->s, L->l, F->f, P->p),
and typographic quotes where the typewritten truth has straight ones.
Lines are scaled by their own ink box to 32 pixels, so an all-capital line
gives no size cue between W and w, and thin marks get few pixels; leads:
more all-capital training lines (screen queued), an input height of 48.

## Screen: bilevel lines at 0.5 instead of 0.25 (fa13-bil5 vs fa13-tw)

The blur diagnostic hinted that bilevel scans are underrepresented. Against
the same-seed controls:

| Set | Seed 31 | Seed 32 |
|---|---|---|
| BnL lines | +0.024 (p 0.38) | +0.017 (p 0.53) |
| NOD | +0.025 (p 0.70) | -0.034 (p 0.040) |
| Tapuscorpus | +0.061 (p 0.098) | 0.000 |
| tuning UNLV (ISRI) | -0.004 (p 0.72) | -0.023 (p 0.0014) |

UNLV moves by hundredths at most; not adopted. The bilevel share is not
the cause of the modern-print gap.

## Layout: paper grain on high-resolution scans no longer shrinks the line height

Historical tuning pages (docs/plan_context/holdout.md; OCR-D VD prints,
FONDUE 16th c., OCR17plus, SETAF, 1,009 pages, outside the holdout) read at
30.32% against Tesseract's 19.93% (script models); the 100 worst pages held
half the excess. Many were read as stray marks: on a 4267x7982 Racine page,
88% CER at full size and 8% at half size. The first line-height estimate, a
plain median of row runs, came out 8-17 pixels against lines of 84-171,
because 4-pixel paper grain makes far more short runs than text does; the
refined estimate, capped at four first estimates, then fell below a line and
lines were cut into word fragments.

Fix: where the plain median is implausibly small (more than 250 lines for
the region), the first estimate takes the larger of it and the
height-weighted median of runs up to 1/8 of the region. Variants:

| Variant | hist tuning | UNLV (ISRI) | BHL | NOD, BnL, Tapuscorpus |
|---|---|---|---|---|
| weighted median, region cap only | -1.18 (p 0.004) | +1.12 (zones a few lines tall) | +0.06 | 0 |
| larger of plain and weighted | -1.18 | -0.00 | +0.06 (p 0.0002; picture plates read empty) | 0 |
| that, only where the plain median is implausible (adopted) | -2.51 (p 0.0001) | 0.00 | +0.01 (p 0.19) | 0 |

Per collection with the fix: fondue16 23.11 -> 20.69, ocr17 22.47 ->
18.41, setaf-romain 25.09 -> 21.54, setaf-vingle 44.05 -> 43.93, vd-sbb
30.86 -> 28.13. Still behind Tesseract (19.93%). Next on these pages: dark
scan borders (the black page edges become Sauvola speckle that lines
absorb; cropping them took one VD page from 31% to 19%).

## Screen: all-capital lines at 0.15 instead of 0.06 (fa13-up15 vs fa13-tw)

doe3 reads capitals as lowercase in all-capital lines (W->w, S->s), where a
line scaled by its own ink box gives no size cue. Against the controls:

| Set | Seed 31 | Seed 32 |
|---|---|---|
| BnL lines | +0.014 (p 0.60) | +0.010 (p 0.73) |
| NOD | -0.031 (p 0.51) | -0.026 (p 0.35) |
| Tapuscorpus | +0.113 (p 0.0002) | -0.068 (p 0.035) |
| tuning UNLV (ISRI) | -0.029 (p 0.0006) | -0.043 (p 0.0001) |
| doe3 case edits | 1,053 -> 885 | 923 -> 723 |

A small, replicated gain on UNLV, with case errors down 16-22%; Tapuscorpus
moves in opposite directions on the two seeds. Kept for the combined run.

## Layout: scanner borders are paper

Book scans keep the scanner bed or the next page's edge beside the page.
Near-black with sensor noise, it became Sauvola speckle (the threshold sits
just under the window mean), every line ran into it and no blank rows
separated the lines (a synthetic page read 0 of 10 lines). Large dark
regions (pixels under 80) touching the image edge and spanning 1/20 of the
shorter side in either direction are now erased from the ink mask; a solid
bar inside the page and a letter cut by the edge stay. A window-mean rule
was tried first and dropped: on small pages its window (15 pixels) is
narrower than a thick bar.

Historical tuning pages 27.81% -> 27.12% (-0.69, p 0.0001; vd-sbb 28.13 ->
27.09, setaf-romain 21.54 -> 21.00, setaf-vingle 43.93 -> 42.93); NOD
-0.047, UNLV -0.018, BHL -0.005 (none significant), BnL and Tapuscorpus
unchanged. One VD page: 84% before either layout fix, 31% after the
line-height fix, 20% now (Tesseract 13%).

## Layout: tightly set lines are cut, not dropped; the scanner-border rule withdrawn

Dense italic (Corneille 1664 in OCR17plus) lost ten or more lines a page:
descenders and ascenders cross every gap, so no row fell under the band's
valley threshold (0.3 of the median row ink), the block stayed one band
five lines tall, and looksLikeText dropped it as a picture (bands of 472-502
rows at a line height of 94, ink density 0.14-0.16). A band over four lines
tall at print density is now cut at a line gap (the valley test
splitTallLines uses, now Analyzer.lineCut) and each part judged again.
Against the line-height fix alone: historical tuning pages -1.77 (p
0.0001), UNLV -0.034 (p 0.018), BHL and NOD within noise, BnL and
Tapuscorpus unchanged.

With this in place the scanner-border rule (6e42450) no longer earned its
place: -0.09 on the tuning pages (p 0.48), and a variant that finds the
border by its solid core, so that letters touching a dark page edge are not
erased with it, -0.10 (p 0.42). The holdout had not confirmed the first
version. Both are withdrawn; the dark edges that remain are a smaller
problem than the dropped lines they had been compensating for.

## Input height: 48 pixels against 32 (sweep profile, 6,000 steps from scratch)

The 1.5x model at 32 pixels (id 13, sw13-h32) and at 48 (id 17, sw17-h48),
same a1220e5 trainer, recipe and seed. Training speed 1,665 against about
800 lines/s on the GPU (2.1x the cost).

| Set | 32 px | 48 px | 48 - 32 |
|---|---|---|---|
| BnL lines | 2.255% | 2.022% | -0.233 (p 0.0004) |
| NOD | 1.197% | 1.126% | -0.070 (p 0.24) |
| Tapuscorpus | 9.323% | 9.099% | -0.224 (p 0.015) |
| tuning UNLV (ISRI) | 2.878% | 2.903% | +0.025 (p 0.62) |
| historical tuning pages | 26.363% | 24.160% | -2.203 (p 0.0001) |

The historical pages gain most; typewritten UNLV does not move, so the
thin marks dropped on doe3 are not a matter of input resolution. The
64-pixel run (id 18) is queued.

## Historical scoring: private-use characters folded (91df855)

The VD prints in the historical tuning pages are OCR-D level-3 text: 2% of
characters are private-use ligatures and letters (c-h 8,292, long s with t
4,032, long s with i 1,679, u with e above 1,679, ...), which any reader
was charged for. Folded by their MUFI and OCR-D names, the tuning numbers
become: Tesseract script models 16.92% (was 19.93%), collection languages
19.24% (22.30%), ocrz a1b96db 23.87% (26.04%); 32-pixel sweep model 24.27%,
48-pixel 21.75% (-2.52, p 0.0001). Earlier tuning-page figures in this file
are without this folding. Remaining large letter errors on these pages:
long s read as f (5,644; the charset has no long s), and recognition of
Fraktur and early-modern type generally.

## Narrow gutters of tightly set columns

The SETAF Bible index (three tuning pages, 74% CER against Tesseract's 25%)
is set in three gothic columns 34 and 40 pixels apart, with a line height of
54 and a word space of 27: the gutters are 1.3 to 1.5 word spaces, below the
one-line-height floor of `columnGap`, so every line was read across all
three columns. A gap at least a word space wide (half a line height when no
word space is measured) now counts as a gutter when text flanks it over 12
line heights of rows, and neither side is a table's. Proportional word
spaces never stay aligned that long.

Against a1b96db, MUFI-folded: historical tuning pages 23.87% -> 23.60%
(-0.28, CI -0.57 to -0.04, p 0.007; the three index pages 74% -> 61%, a
Pradon page 22.9% -> 8.8%; 63 pages better by 3,532 edits, 51 worse by 440,
none by more than 9). Tuning UNLV (ISRI) -0.004 (p 0.46), BHL -0.049
(p 0.41), NOD, BnL and Tapuscorpus unchanged. What remains on the index
pages: 80 of their 213 line boxes are in the dark scanner-bed strips beside
the page, and the gothic type itself.

## Narrow gutters with overhangs, and tables of figures

After f6e398a the first gutter of index pages 838 and 842 was still read
across: line-end hyphens and overhanging letters put 15 to 41 pixels of
ink in each of its columns, over the 1% (dust) a gap column may hold. A
gap narrower than `columnGap` may now hold up to a line height of ink per
column (`narrowGutter`), and any narrow gutter needs a text column of 12
line heights on each side, measured to the nearest strictly empty gap a
third of a line height wide (`columnBeside`); a side reaching the block's
edge needs only not be a table's side. Variants tried on the way, against
f6e398a:

| Variant | Historical tuning | UNLV | BHL | NOD |
|---|---|---|---|---|
| ink allowance only (ng2) | -0.36 | +0.067 (p 0.007) | -0.01 | +0.03 |
| minimum a third of a line height (ng3) | -0.71 | +0.208 (p 0.0002) | +0.10 | +0.078 (p 0.015) |
| 12-line columns, thin sides exempt (ng7) | -0.44 | +0.019 | -0.05 | +0.035 |
| edge sides only, strict neighbor gaps, bridged marks (ng10) | -0.33 (CI -0.82 to 0.03) | -0.002 | -0.064 (p 0.004) | +0.022 (p 0.19) |

ng2 split a table of figures (doe3 6294_166) whose columns are 8 line
heights apart; ng3 also let through word spaces lined up over five lines
above two pictures (NOD j034); ng7 accepted gaps between a picture's
stripes (j013, Das Chitinskelett) as columns beside bars; a column measured
to the loose neighbor gap of an indent or a few marks came out 3 pixels
wide on Conchologia 0236. ng10 reads pages 838 and 842 column by column
(-1,840 and -1,774 edits) and gives back about 450 edits of f6e398a's gains
on Pradon, branchri and durrgeda, where a strictly empty narrow gap now
fails the column test. Page 841 still reads two of its columns as one: its
gutter (20 pixels clear, 26 with overhangs) is narrower than half its line
height, and its word space goes unmeasured because the scanner border inks
every row.

## Input height 64 pixels (sweep profile, id 18, sw18-h64)

Same a1220e5 trainer, recipe and seed as the 32- and 48-pixel runs;
476-481 lines/s on the GPU (0.6x the 48-pixel speed). Against 48 pixels:

| Set | 48 px | 64 px | 64 - 48 |
|---|---|---|---|
| BnL lines | 2.022% | 1.967% | -0.055 (p 0.32) |
| NOD | 1.126% | 1.331% | +0.204 (p 0.0001) |
| Tapuscorpus | 9.099% | 11.205% | +2.107 (p 0.0001) |
| tuning UNLV (ISRI) | 2.903% | 3.266% | +0.363 (p 0.0001) |
| historical tuning pages (MUFI-folded) | 21.75% | 27.18% | +5.43 (p 0.0001) |

At 6,000 steps the 64-pixel model is worse everywhere but BnL; it may be
undertrained for its larger input, but at 0.6x the speed it would need far
more GPU time to show otherwise. The next full run uses 48 pixels.

## Word space measured in strips (ng11, not kept)

measureWordSpace finds line bands across the whole page width, so columns
whose lines are not on the same baselines leave no blank row and the
measurement fails (SETAF index page 841: one page-high band). Measured in
strips eight line heights wide instead, against 23f8a97: historical tuning
-0.006 (p 0.84), UNLV +0.033 (p 0.10), BHL +0.023 (p 0.39), NOD, BnL and
Tapuscorpus unchanged; page 841 still reads two columns as one, its gutter
being narrower than its now-measured word space. Not committed (git stash
"word space measured in strips (ng11)").

## Combined fine-tunes (letter_spaced 0.03 + upper_fraction 0.15)

Against fa13-tw / fa13-tw-s32: seed 1 BnL +0.046 (p 0.23), NOD -0.057
(p 0.51), Tapuscorpus +0.023 (p 0.66); seed 32 BnL -0.031 (p 0.20), NOD
-0.136 (p 0.0001), Tapuscorpus -0.099 (p 0.03). UNLV, the set the two
options aim at, not yet scored: rescore all four with one reader
(unlveval.sh u2-NAME with evalbin/ocrz-a1220e5) before deciding.

## Edge sides measured from the gap (ng12, parked)

After 23f8a97 the column test measures a side that reaches the region's
edge from the end of the skip over sparse columns, so a speckled margin
before a strip of page edges (vd-sbb branchri 22) leaves a 123-pixel
"column" (a table's side) and the gutter before the text is refused.
Measured from the gap itself (as f6e398a measured sides), against 23f8a97:
historical tuning -0.042 (CI -0.067 to -0.020, p 0.0001; branchri -82,
durrgeda 16 -38), BHL, NOD, BnL and Tapuscorpus flat, UNLV +0.008 (n.s.)
but all of it one zone: a program listing (doe3 1788_229, +241) whose
line numbers, of varying length, leave sparse columns before the code, so
the number column now measures wide and is cut off from its lines. Width
cannot tell a page-edge strip from a column of line numbers; whether the
side's ink lies on the text rows beside it (numbers do, page edges run
between them) could. Parked in git stash "edge sides measured from the
gap (ng12)".

## Long s trained (fa13-ls, eddcbe7 trainer, long_s 0.3)

Fine-tunes of full-a13 with long s set by rule on 0.3 of book lines in
faces that have the glyph (2,374 of 6,709 selected fonts; 5 of 12
blackletter), against fa13-tw / fa13-tw-s32, all read with the 946d947
reader (LM scores long s as s):

| Set | seed 1 | seed 32 |
|---|---|---|
| historical tuning, folded | 21.64 -> 19.79 (-1.85, p 0.0001) | 21.37 -> 19.66 (-1.72, p 0.0001) |
| historical tuning, raw | 24.79 -> 23.39 (-1.40) | 24.57 -> 23.35 (-1.22) |
| BnL | -0.007 (p 0.86) | -0.010 (p 0.80) |
| NOD | +0.029 (p 0.59) | -0.061 (p 0.09) |
| Tapuscorpus | +0.023 (p 0.57) | +0.135 (p 0.0007) |

The model writes long s 19,356 times on the tuning pages (transcriptions:
21,940) and f 19,329 times instead of 36,084: long s had been read as f
far more often than the 5,644 errors counted before. Modern pages: 9 long
s in the fa13-ls readings of NOD and BnL (control 0). Next full run's
recipe includes long_s 0.3; blackletter fonts with the glyph are few.

## Edge strips tell themselves from line numbers by their rows (ng13)

The parked ng12 idea, done the other way round: a side reaching the
region's edge and narrower than a text column (6 line heights) counts as
a strip of page edges or a rule only when its ink falls on rows blank
across the gap at least half as often as rows do at large
(inkBetweenRows); line numbers sit on the rows of their lines. This also
replaces the plain exemption of edge sides under a line height, which
would cut one- and two-digit line numbers off. Against 23f8a97:
historical tuning 23.27% -> 22.99% (-0.277, CI -0.384 to -0.182, p 0.0001;
405 pages differ; durrgeda 4 -287, glauanno 38 -237, Chansons spirituelles
236 -157), BHL, NOD, BnL and Tapuscorpus flat, UNLV +0.008 (p 0.81) with
the same program listing (doe3 1788_229, +241): its line numbers include
some with no code after them, so their ink does fall on blank rows.

Combined fine-tunes, tuning UNLV (ISRI wildcard), all four read with
a1220e5: fa13-combo 2.862% -> 2.799% (-0.064, CI -0.104 to -0.026,
p 0.0013), fa13-combo-s32 2.831% -> 2.701% (-0.130, CI -0.183 to -0.085,
p 0.0001). With BnL, NOD and Tapuscorpus flat or better, letter_spaced 0.03
and upper_fraction 0.15 join the next full run's recipe.

## Fraktur faces with long s, and a heavier blackletter share (fa13-fk, fa13-fkw)

Long s helped German Fraktur (vd-sbb) about half as much as roman type
(-1.2/-1.1 against -2.4 to -2.8 on the French collections), and blackletter
was 0.24% of training lines (12 faces at weight 2 among about 7,000), only
5 of them with the glyph. Five OFL faces with long s from the Freie Fraktur
collection were added (Frankendeutsch, Koch Fette Deutsche Schrift,
Offenbacher and Renata Schwabacher, UnifrakturCook Light; a sixth,
UnifrakturMaguntia16, fails the trainer's basic-Latin probe). Fine-tunes of
full-a13 with long_s 0.3 on the eddcbe7 trainer, against fa13-ls (seed 1),
historical tuning pages read with the 946d947 reader:

| Set | fa13-fk (faces added) | fa13-fkw (also blackletter weight 20, about 2.4% of lines) |
|---|---|---|
| historical tuning, folded | -0.096 (p 0.0005) | -0.843 (CI -0.918 to -0.769, p 0.0001) |
| vd-sbb (Fraktur) | 18.14 -> 18.01 | 18.14 -> 16.87 |
| setaf-vingle (gothic index) | 34.04 -> 33.95 | 34.04 -> 32.59 |
| NOD | -0.011 (p 0.52) | -0.064 (p 0.31) |
| BnL | -0.031 (p 0.30) | +0.017 (p 0.64) |
| Tapuscorpus | -0.148 (p 0.0004) | -0.198 (p 0.0001) |

The faces alone barely register at weight 2; the share of blackletter lines
is what mattered.

The cost: tuning UNLV (ISRI wildcard, a1220e5 reader) 2.838% -> 2.883%
for fa13-fkw against fa13-ls (+0.045, CI +0.024 to +0.068, p 0.0002),
since a heavier blackletter share takes lines from modern faces.

Replicated on seed 32 (fa13-fkw-s32 against fa13-ls-s32): historical tuning
19.655% -> 18.895% (-0.760, CI -0.841 to -0.682, p 0.0001; vd-sbb 17.03,
setaf-vingle 31.73), Tapuscorpus -0.127 (p 0.006), NOD -0.022 and BnL
+0.022 (n.s.), UNLV +0.137 (CI +0.088 to +0.195, p 0.0001). The UNLV cost
is all doe3 (+0.281 points of that set on seed 32, +0.098 on seed 1; bus,
mag and news within 0.03 either way). About a third is table-of-contents
leaders read as spaced dots (". . . ." where the page's leaders, counted by
the truth's wildcards, are unspaced: 110 such runs against 53); the rest is
spread over the typewritten text. Weight 10 is tried next for a middle point.

Weight 10 (fa13-fkw10-s32, seed 32): historical tuning -0.419 against
fa13-ls-s32 (vd-sbb 17.19), UNLV +0.086, Tapuscorpus -0.157; against weight
20 it gives back +0.341 on historical pages to win -0.051 on UNLV. The gain
and the cost both scale with the blackletter share.

## Real lines: GT4HistOCR (fa13-gt4)

The fa13-fkw recipe (seed 1) plus corpus/cache/real/gt4histocr-250 (19,828
lines from 87 books, tools/prepare-gt4histocr) as a second --real
directory: 37,016 real lines, drawn uniformly at real_fraction 0.1, so about
half the real draws are GT4HistOCR. Against fa13-fkw:

| Set | fa13-fkw -> fa13-gt4 |
|---|---|
| historical tuning, folded | 18.947% -> 15.000% (-3.947, CI -4.154 to -3.743, p 0.0001) |
| historical tuning, raw | 22.596% -> 19.451% |
| vd-sbb (Fraktur) | 16.87 -> 12.10 |
| setaf-vingle (gothic index) | 32.59 -> 25.56 |
| NOD | -0.082 (p 0.0001) |
| BnL | -0.070 (p 0.054) |
| Tapuscorpus | -0.099 (p 0.014) |
| UNLV | +0.056 (CI +0.007 to +0.108, p 0.029) |

No GT4HistOCR book is a tuning or holdout work (docs/training_sources.md),
so this is not memorized pages; the sealed holdout will say how much of it
carries over.

Against Tesseract with the Fraktur and Latin script models on the same
tuning pages (16.921%): fa13-gt4 15.00% overall; vd-sbb 12.10 vs 14.56,
setaf-vingle 25.56 vs 30.31, setaf-romain 15.80 vs 18.07, but fondue16
13.56 vs 13.18 and ocr17 12.09 vs 10.67 (French antiqua) still behind.

Replicated on seed 32 (fa13-gt4-s32 against fa13-fkw-s32): historical tuning
18.895% -> 15.057% (-3.837, p 0.0001; vd-sbb 12.33), NOD -0.120
(p 0.0001), BnL -0.060 (p 0.11), Tapuscorpus +0.097 (p 0.014), UNLV +0.060
(p 0.025).

With real Fraktur lines the synthetic blackletter share hardly matters:
fa13-gt4w2 (weight 2, seed 1) against fa13-gt4 (weight 20): historical
tuning +0.062 (p 0.008), UNLV +0.010 (p 0.24), Tapuscorpus -0.109 (p 0.010),
BnL -0.053 (p 0.065), NOD +0.042 (p 0.97). The full run takes weight 2 (the
two seeds without real lines charged weight 20 on doe3) with the Freie
Fraktur faces and the GT4HistOCR sample. Against the long-s fine-tune alone,
fa13-gt4w2 is historical tuning -4.728, Tapuscorpus -0.406, NOD -0.104, BnL
-0.106, UNLV +0.110 (p 0.0003): the real lines cost about a tenth of a point
on UNLV, which letter_spaced and upper_fraction (-0.064, -0.130 on their
own) roughly win back.

real_fraction 0.2 with the GT4HistOCR sample (fa13-gt4rf2, weight 2, seed
1) against fa13-gt4w2 (0.1): historical tuning 15.062% -> 14.590% (-0.472,
p 0.0001; vd-sbb 11.78), UNLV -0.037 (p 0.002), BnL -0.098 (p 0.0002),
Tapuscorpus -0.017 (n.s.), NOD +0.069 (CI -0.002 to +0.168, p 0.13): NOD
leans the same way as with more BnL lines before. Seed 32 is being run
before adopting it.
Seed 32 (fa13-gt4rf2-s32 against fa13-gt4-s32, both weight 20): historical
tuning -0.388 (p 0.0001; vd-sbb 11.99), but Tapuscorpus +0.410 (CI +0.329 to
+0.492, p 0.0001), BnL +0.098 (p 0.004), NOD +0.039 (n.s.), UNLV +0.017
(n.s.). The modern sets disagree across seeds and one cost is large, so
real_fraction stays 0.1 in the full run.

Typewriter strikes, page-level UNLV (open since the line screen): fa13-strk
against fa13-tw -0.019 (p 0.13; doe3 -0.034 points), seed 32 -0.035
(CI -0.051 to -0.019, p 0.0001; doe3 -0.067). Small but on both seeds, with
no consistent harm on the line sets, so typewriter_strikes 0.5 joins the
full run's recipe (not screened together with the other options).

## The full run's recipe from scratch on the sweep profile (sw17-r2)

Before the 16,500-step run, its whole recipe was trained once on the
6,000-step sweep profile at 48 pixels (id 17, BASE none, seed 31): long_s
0.3, letter_spaced 0.03, upper_fraction 0.15, typewriter_strikes 0.5, the
five Freie Fraktur faces at blackletter weight 2 and the GT4HistOCR sample.
The options had been screened one by one as fine-tunes of the 32-pixel
model, never together and never from scratch. Against sw17-h48 (the same
profile with the old recipe), both read by the same readers (946d947 for
the historical pages, a1220e5 for the rest):

| Set | sw17-h48 | sw17-r2 | r2 - h48 |
|---|---|---|---|
| historical tuning (folded) | 21.082% | 13.713% | -7.369 (p 0.0001) |
| historical tuning (raw) | 24.314% | 18.322% | -5.992 (p 0.0001) |
| tuning UNLV (ISRI) | 2.936% | 2.820% | -0.116 (p 0.0001) |
| NOD | 1.126% | 1.041% | -0.085 (p 0.0002) |
| BnL lines | 2.022% | 1.974% | -0.048 (p 0.38) |
| Tapuscorpus | 9.099% | 8.621% | -0.478 (p 0.0001) |

Nothing loses. Per collection (folded, h48 -> r2): vd-sbb 18.78 -> 11.07,
setaf-vingle 35.72 -> 24.39, setaf-romain 19.10 -> 14.22, fondue16 17.23
-> 11.47, ocr17 15.60 -> 10.79. A 6,000-step model from scratch now beats
the 18,500-step fine-tune fa13-gt4w2 (15.062%) and Tesseract's script models
(16.921%) overall and on every collection but ocr17 (10.79 vs 10.67).
(The 24.160% for sw17-h48 in the 48-pixel section was read by an older
reader before the private-use and layout changes; 21.082% is the matched
figure.)

The first scoring of sw17-r2 gave 100% on every set: its OCRZ_BIN was an
October 24 reader that cannot load architecture 17, and the scoring scripts
discard the reader's stderr, so every reading came back empty. The local
experiment runner now reads one line before scoring and stops when the
reading is empty.

## French antiqua: italic lines kept joined (lineCut's dense body)

Against Tesseract's script models, fa13-gt4w2 read French antiqua with
fewer errors in every recognition class (letters -0.99 and -1.85 points,
punctuation -0.62 and -0.68 on fondue16 and ocr17) and still lost overall,
all of it on omitted text: 3.17 against 0.92 points on fondue16, 4.81
against 0.27 on ocr17 (tools/error-breakdown on the folded readings). Half
the ocr17 omissions were six pages of Corneille 1664 (tightly set italic
Examen pages), most of fondue16's desRoches 1585 (italic verse).

On those pages two and three lines joined by long s, f and p were kept as
one box and read as one line. splitTallLines offered them to lineCut, which
found a clean valley (4 to 8% of the smaller side's peak) but refused the
cut because each side's dense band (rows with at least half the peak, the
x-height band) was under half the line-height estimate: 46-48 rows against
48 on Corneille 0040, 31-33 against 33 on desRoches 58. In this italic the
x-height band is a third of the pitch and the estimate is near the pitch.

A third everywhere (ocrz-body3 against ocrz-body2, same tree, fa13-gt4w2):
historical tuning -0.744 (p 0.0001) but BHL +0.006 (p 0.045), from false
cuts on plate labels and on a line with marks above it (Trudy 0158), whose
valleys hold a fifth to a half of the peak. A third only across a valley of
at most an eighth of the smaller peak, half otherwise (ocrz-bodyg):

| Set | half | gated third | change |
|---|---|---|---|
| historical tuning (folded) | 14.844% | 14.106% | -0.737 (p 0.0001; 45 pages differ) |
| historical tuning (raw) | 19.319% | 18.581% | -0.737 (p 0.0001) |
| BHL | 5.001% | 5.001% | -0.000 (p 0.86; 7 pages differ) |
| tuning UNLV (ISRI) | 2.923% | 2.923% | -0.000 (1 page differs) |

Per collection: ocr17 11.96 -> 9.13, fondue16 13.61 -> 11.28, setaf-romain
-0.20, vd-sbb -0.03, setaf-vingle +0.01. French antiqua now passes
Tesseract's script models (fondue16 13.18, ocr17 10.67).

Sealed historical holdout (first look at this rule, tools/holdout-score
pages suite, fa13-gt4w2 with the LM): half 14.686%, gated third 14.207%
(-0.479, CI -0.709 to -0.280, p 0.0001; no collection worse). Tesseract's
script models read the same holdout at 16.38%.

## Heavy blur on NOD, revisited (fa13-gt4w2, dee5f6e reader)

The NOD color blur variant (03) that ft-expanded read at 45.2% against
Tesseract's 22.9% now reads at 9.421% with fa13-gt4w2, Tesseract best still
22.858%. The bilevel blur variant (09) reads at 53.045% against 51.650%,
and for both engines nearly all of it is omitted text (47.6 and 38.9
points): on 124 of the 322 pages almost nothing is read because blurring
and then thresholding left only fragments of each stroke. The line boxes
are found (e009: every text line has its box); the lines themselves are
unreadable by eye at full resolution. No layout or training change is
indicated for 09; 63 pages lose 30-95% and may hold something, at low
priority.

## Page-edge strips beside a wide gap (pageEdgeStrip)

With the italic cut in place, the class where ocrz still trailed
Tesseract's script models on every historical collection was omitted text
(ocr17 +1.91 points, vd-sbb +1.07, setaf-romain +0.77, setaf-vingle +0.49).
On OCR17 Pradon 1697 0038 the stacked edges of the following leaves stand
at the page's left edge, about two line heights wide, then five line
heights of paper before the text. The gap is wide, but gutterQualifies
took the strip for a table's column (a side between one and six line
heights), so no column was cut, every line box ran from the strip into the
text, and half the lines had no box of their own. ng13 had taught the
narrow-gutter path to tell page edges by ink between the text rows; the
wide-gutter path had no such exemption.

Exempting an edge side whose ink falls between the rows (inkBetweenRows
alone), against dee5f6e: historical tuning -0.584 (p 0.0001, 534 pages
differ) but BHL +0.055 (p 0.002) and UNLV +0.012 (p 0.049): index and table
columns of figures with a heading or marks on rows their names leave blank
pass that test (Birds 0334: 0.30 against 0.33 at large) and were cut off
from their names. Row coverage separates them: the Pradon strip has ink on
99% of the region's rows, the index columns on 45-58%. A side now counts as
page edges only with ink on nine tenths of the rows as well (ocrz-strip2):

| Set | dee5f6e | strip2 | change |
|---|---|---|---|
| historical tuning (folded) | 14.106% | 13.651% | -0.455 (p 0.0001; 210 pages differ) |
| historical tuning (raw) | 18.581% | 18.167% | -0.415 (p 0.0001) |
| BHL | 5.001% | 5.002% | +0.001 (p 0.31) |
| tuning UNLV (ISRI) | 2.923% | 2.923% | 0.000 (p 0.86) |
| NOD clean pages | 1.206% | 1.207% | +0.001 (p 0.50) |

Every historical collection gains: setaf-romain 14.66 -> 13.09, setaf-vingle
-0.34, vd-sbb -0.34, ocr17 -0.31, fondue16 -0.28. Strips inked on fewer
rows (the unguarded version's further 0.13) are left for later.

Sealed historical holdout (first look at this rule, fa13-gt4w2): 14.207% ->
13.836% (-0.371, CI -0.624 to -0.159, p 0.0004); gallica-17e +0.011, every
other collection better (Tesseract's script models: 16.38%).

## Dense bands measured against typical rows (heavyRows)

After the strip rule, ocr17 still omitted 1.92 points against Tesseract's
0.27. On Racine 1676 0049 three lines formed one band 504 rows tall (4.3
line heights of 117), too tall for one line, and lineCut refused to cut it
across a clean valley (100 against peaks of 1,249 and 1,626): below the cut
the dense band was 30 rows against the 39 required. Each x-height band
there holds 520-1,150 ink pixels a row with one row of 1,626, so rows with
half of that heaviest row made only short runs at the band's top and
bottom, and the band was dropped as a picture.

The dense band is now measured against each side's typical heavy row (the
mean of its rows holding at least the side's mean). Everywhere, against
5c4cedd: historical tuning -0.422 (p 0.0001; ocr17 8.82 -> 6.99), BHL and
UNLV flat, but NOD clean pages +0.052 (p 0.0001): pictures whose hatching
had failed the cut were now cut into line-shaped pieces and read as
garbage (d014, a086, j033). Only across a clean valley, as for the third of
a line height (ocrz-heavyg):

| Set | 5c4cedd | heavyg | change |
|---|---|---|---|
| historical tuning (folded) | 13.651% | 13.266% | -0.385 (p 0.0001; 73 pages differ) |
| historical tuning (raw) | 18.167% | 17.779% | -0.387 (p 0.0001) |
| BHL | 5.002% | 4.991% | -0.011 (p 0.09) |
| tuning UNLV (ISRI) | 2.923% | 2.923% | 0.000 (1 page differs) |
| NOD clean pages | 1.207% | 1.218% | +0.011 (p 0.13; 4 pages differ) |

Per collection: ocr17 8.82 -> 6.97, setaf-romain 13.09 -> 12.50, fondue16
-0.19, vd-sbb -0.07, setaf-vingle +0.01.

Sealed historical holdout (first look, fa13-gt4w2): 13.836% -> 13.348%
(-0.488, CI -0.640 to -0.350, p 0.0001); ocrd-structure +0.008, every other
collection better.

## Further cut candidates where a band would be dropped

vd-sbb durrgeda 51 lost its running head and first four lines: one band
too tall for a line, and lineCut tested only the lowest row of its middle
half, which lay in the gap under the short head (195 against the head's
peak of 268) and failed, though the gaps between the text lines would have
passed. lineCut now tries up to six candidates, each the lowest row at
least half a line height from those tried. With the extra candidates on
both paths (ocrz-cands), against 4f0c557: historical tuning -0.129
(p 0.001; vd-sbb -0.26) but BHL +0.004 (p 0.006), the second choice
splitting a line with marks above it (Trudy 0158) in splitTallLines, where
a box left whole is still read. Only in emitText, where a band left whole
is dropped (ocrz-cands2):

| Set | 4f0c557 | cands2 | change |
|---|---|---|---|
| historical tuning (folded) | 13.266% | 13.211% | -0.055 (p 0.03; 29 pages differ) |
| BHL | 4.991% | 4.992% | +0.001 (p 0.13) |
| tuning UNLV (ISRI) | 2.923% | 2.923% | 0.000 (no page differs) |
| NOD clean pages | 1.218% | 1.229% | +0.010 (p 0.25; 3 pages) |

Sealed historical holdout (first look): 13.348% -> 13.334% (-0.013, CI
-0.043 to +0.015, p 0.37): not confirmed. Kept because it only acts where
the alternative is to drop a band of text and costs nothing measured;
its gain is small and rests on the tuning pages.

## Boxes narrower than a glyph

Guillet 1546 (fondue16) has the edges of the following leaves down its
left margin: two or three parallel hairlines, broken into pieces 11 to 67
rows long, too short for the rule eraser (runs over six strokes or a
twelfth of the page). Each piece became its own line box, 6 to 14 px wide
against a line-height estimate of 39 to 46, and read as "Ill", "ll" or
"Il": about 300 inserted characters on seven pages. looksLikeText now
rejects a box under 2/5 of a line height wide. Such a box holds one narrow
glyph at most (i, l, 1, a stop), and a lone stroke reading was already
dropped (recognize.isStrokeNoise). A two-digit margin number, about 0.7 of
a line height, stays. Against c1ab4eb (ocrz-cands2), fa13-gt4w2:

| Set | cands2 | narrow | change |
|---|---|---|---|
| historical tuning (folded) | 13.211% | 13.135% | -0.076 (p 0.0001; 273 pages differ) |
| BHL | 4.992% | 4.990% | -0.002 (p 0.0002) |
| tuning UNLV (ISRI) | 2.923% | 2.918% | -0.005 (p 0.0001) |
| NOD clean pages | 1.229% | 1.207% | -0.022 (p 0.0001) |

Every historical collection improves (fondue16 10.81 -> 10.52, setaf-romain
12.42 -> 12.28). Two pages lose: vd-sbb betrdrzwt 61 (+154 edits) and ocr17
Scudery 1639 0018 (+93). Neither lost a narrow box of text. splitTallLines
splits a box taller than 1.6 times the median box height, and the narrow
junk boxes had held that median down. On betrdrzwt 61, 7 of 29 boxes are
two merged lines (93 to 135 px against 44 to 85 px for single lines).
Without the junk the median is 68, the bound 109, and the pairs at 93 to
106 px stay whole and read as one garbled line.

Sealed historical holdout (first look): 13.334% -> 13.243% (-0.091, CI
-0.113 to -0.071, p 0.0001); every collection better.

### Small numbers under the cutoff (not adopted)

The cutoff is 2/5 of the page's line height, and larger type on a page
inflates that estimate, so small single digits fall under it too. Between
cands2 and narrow, 14 lone-digit lines were lost on the four tuning sets;
3 were real (UNLV doe3 6279_028 line number 7 at 0.39 of a line height,
Conchologia 0626 plate number 2 at 0.25, desRoches 1585 ode number 3 at
0.27) and 11 were specks. The width-to-height ratio of the box does not
separate them: Guillet's hairline pieces are often as squat as a digit
(page 20: 15 of 23 at 0.4 or more).

Dropping narrow boxes only when they read as strokes would have brought
back about 350 other junk readings on the historical set ("f", "à", "a",
"E"), so the test was the converse: layout marks such boxes narrow and the
recognizer keeps a narrow box only when it reads as a number
(ocrz-nrwdig2, full-a13r, against ocrz-0aaae06). A first version let the
kept pieces into splitTallLines' usual height, where they outnumber the
lines on some pages and lowered it; that split real joined pairs (Bruyere
1688 0020, betrdrzwt 61, 852691769 512, desAutels 1550 22), which shows the
lower-third reference still misses pairs there, but by accident. With
narrow boxes left out of that statistic the only differences on all four
sets were 10 lone numbers: historical +0.001 (p 0.28), BHL, UNLV and NOD
unchanged. Three are in the answer keys and real (desRoches 8 "3",
Conchologia 0626 and 0638 "2"). The rest are a dithered page edge, a
fore-edge strip, gutter shadows, show-through, a shell drawing and a speck,
read at confidence 0.73 to 0.95, against 0.83 and 0.84 for the real ones,
so neither confidence nor box size separates them. Parked in a stash; no
holdout look spent. Telling a printed numeral from a speck would need the
box's surroundings (a dark border or gutter beside it, text above or
below), and three cases are too few to tune that on.

### Pairs half again as tall as a line (not adopted)

On tightly set pages a box of two joined lines is only about 1.55 times
the usual height, because single-line boxes already carry ascenders and
descenders: Bruyere 1688 0020 has single lines of 222 to 319 px, a usual
height of 255 and a pair of 395 px; desAutels 1550 22 has 118 px against
76. Both stay under the 1.6 bound. A bound of 1.5 (ocrz-split15, full-a13r,
against ocrz-0aaae06):

| Set | 0aaae06 | split15 | change |
|---|---|---|---|
| historical tuning (folded) | 11.354% | 11.335% | -0.019 (p 0.12; 4 pages differ) |
| BHL | 5.020% | 5.021% | +0.000 (p 0.50) |
| tuning UNLV (ISRI) | 2.760% | 2.760% | 0.000 |
| NOD clean pages | 0.962% | 0.962% | 0.000 |

The four historical pages all improve (Scudery 1641 0042 -119 edits,
glauanno 16 -49, desAutels 22 -27, Bruyere 0020 -14). The losses: a figure
label row in BHL Daschitinskelett 0042 split in two (+5), Conchologia 0538
(+2), and UNLV mag 8094_052 (+6), where the display heading HAIRSTYLING was
cut through and read as "AIS IT LINU": lineCut's guard against cutting
tall capitals did not hold for it. Holdout (one look): 11.487% -> 11.479%
(-0.008, CI -0.026 to 0.002, p 0.50; 3 lines differ). Same direction, not
confirmed, and the failure mode is likely commoner in magazines and
newspapers than here. Parked; the next step is to find why the heading's
cut qualified, then try the lower bound with that fixed as a new question.

Why the heading's cut qualified: in the ink mask, condensed bold capitals
count as roughly their outlines, and their top and foot bars make dense
rows (121 and 94 pixels) with only stems between (47 at the cut row), the
profile of two joined lines. A cut row of a pair is crossed only by long
letters, a row through capitals by every stem, so a guard on ink runs was
tried: refuse a cut whose row has more than half the runs of the busiest
row of the box. On the five pages traced it separated cleanly (heading 14
runs against 22; joined pairs 1 to 7 against 40 to 80). On all four
tuning sets it did not. Asked of every cut (cutQualifies) it blocked
emitBand's cuts of dense columns, and asked only in splitTallLines it
still blocked real pairs in dense Fraktur and italic, where long letters
cross nearly every gap: durrgeda 51 +316 edits, herrkurt 13 +129, Piscium
Querelae 0045 +41; historical +0.038 at the 1.6 bound and +0.019 at 1.5.
Traced, those pairs' cut rows carry 0.38 to 0.58 of the busiest row's
runs (durrgeda 49 of 91, Piscium 55 of 109) against the heading's 0.64, too
close for a threshold. The guard did help a few pages (NOD j015 -24, UNLV
news 8251_005 -13, Guillet 1546 20 -8), where it blocked cuts through
letters at the 1.6 bound. Parked in a stash. Something other than stroke
count has to tell display capitals from joined lines: the heading is the
only box of its kind in its zone and its halves would be 23 and 42 rows,
far from equal, but one case is too few to choose on.

## Engraving hatching (rejected)

Montenay 1567 and Sceve 1544 (fondue16) print emblems above their verses.
The pictures are cut into bands a line height tall, each read as junk: about
800 inserted characters, the largest share of fondue16's insertions. A
Montenay engraving's sky and ground are long horizontal hatching strokes;
on text lines, runs at least a line height long hold 0 to 1% of the ink,
on the picture's bands 15 to 53%. A band was taken for hatching when over
a fifth of its ink lay in runs at least a line height and the band's own
height long (the band's height keeps large capitals, whose bars outrun a
body line height). Against eabcd61 (ocrz-narrow):

| Set | narrow | hatch | hatch2 (also over half the rows) |
|---|---|---|---|
| historical tuning (folded) | 13.135% | 13.150% (+0.015, p 0.75) | 13.113% (-0.022, p 0.0001) |
| BHL | 4.990% | 5.067% (+0.077, p 0.0001) | 4.989% (-0.001, p 0.07) |
| tuning UNLV (ISRI) | 2.918% | 2.997% (+0.079, p 0.0001) | 2.935% (+0.016, p 0.04) |
| NOD clean pages | 1.207% | 1.166% (-0.041, p 0.27) | 1.185% (-0.022, p 0.75) |

The share alone dropped short lines that are mostly a dash (BHL Das
Chitinskelett "Mk. 18.—") and UNLV body lines whose serifs touch along the
baseline. Requiring long runs on over half the band's rows kept those, but
still dropped magazine headings, which looked like white type on a black
bar (UNLV mag 8052 "WHAT To look", 8075 "RANCHO MIRAGE, CALIFORNIA"; the
zones were not viewed), and a table header. It recovered only part of the
engravings, and none of Sceve's woodcuts, whose thick black strokes are
not hatching. Not kept: the gain is small and it costs real lines. The
diff is not in the repository; the rule is easy to rebuild from this
description.

## Page-reading confidence floor

readPage drops a line whose mean best-class probability (lineConfidence)
falls under PageOptions.min_confidence, set at 0.6 before fa13-gt4w2.
Picture junk the layout rules could not catch (Sceve's woodcuts, the rest
of Montenay's engravings) mostly reads between 0.6 and 0.7. Scratch readers
on eabcd61, against it (0.6), fa13-gt4w2:

| Floor | historical tuning | BHL | tuning UNLV | NOD clean |
|---|---|---|---|---|
| 0.65 | -0.239 | -0.019 | -0.017 | -0.144 |
| 0.70 | -0.405 (p 0.0001) | -0.023 (p 0.02) | -0.011 (p 0.49) | -0.201 (p 0.0001) |
| 0.75 | -0.445 | -0.013 | +0.049 (p 0.09) | -0.224 |
| 0.80 | -0.239 | +0.015 | +0.210 (p 0.0002) | -0.231 |

0.7 is never worse and close to the best on each set. At 0.7 every
historical collection improves (fondue16 10.52 -> 9.43, setaf-romain 12.28
-> 11.50, vd-sbb 11.40 -> 11.16). Its losses: UNLV short numeric table cells
(doe3 5830 049) and vd-sbb Fraktur lines read half right, which cost less
kept than dropped. Above 0.7 the table cells go first. Read speed is
unchanged. Confidence depends on the model; full-a17 needs this rechecked.

Sealed historical holdout (first look): 13.243% -> 12.721% (-0.523, CI
-0.664 to -0.401, p 0.0001); every collection better.

## Usual box height for splitting joined lines

splitTallLines cut boxes taller than 1.6 times the median box height. On
vd-sbb betrdrzwt 61, 7 of 29 boxes are joined pairs (93 to 106 px) and many
single lines are tall with ascenders and descenders (44 to 85 px), so the
median was 68 and the bound 109: the pairs stayed whole. The narrow-box
rule removed short junk boxes that had held the median down there, which is
why that page lost 154 edits. The usual height is now the box at a third
from the shortest. A box over the bound is still cut only where lineCut
finds a dense body on each side, so tall single lines stay whole. Against
a95269c (ocrz-conf7), fa13-gt4w2:

| Set | a95269c | third | change |
|---|---|---|---|
| historical tuning (folded) | 12.730% | 12.686% | -0.044 (p 0.04; 21 pages differ) |
| BHL | 4.967% | 4.967% | 0.000 (p 0.58) |
| tuning UNLV (ISRI) | 2.907% | 2.908% | 0.000 (p 0.31) |
| NOD clean pages | 1.006% | 1.006% | 0.000 (1 page differs) |

betrdrzwt 61 -189 edits, Scudery 1641 0042 -120, Scudery 1639 0018 -97;
the nine pages that lose lose at most 10 edits each.

Sealed historical holdout (first look): 12.721% -> 12.493% (-0.228, CI
-0.434 to -0.069, p 0.0002; 29 pages differ).

## The full 48-pixel run (full-a17)

Architecture 17 (1.5x width, 48-pixel input), from scratch, 16,500 steps,
batch 800, with the sw17-r2 recipe: long_s 0.3, letter_spaced 0.03,
upper_fraction 0.15, typewriter_strikes 0.5, the five Freie Fraktur faces,
and the GT4HistOCR sample as a --real directory. It trained in 5 h 10 min
(22 h CPU, 10.8 GiB peak, about 800 lines/s); final held-out CER 4.87%.
Against fa13-gt4w2, the 32-pixel fine-tune it would replace, both read by
the reader at 0aaae06 with the o7m10q4l16 language model:

| Set | fa13-gt4w2 | full-a17 | change |
|---|---|---|---|
| historical tuning (folded) | 12.686% | 11.173% | -1.513 (p 0.0001) |
| BHL | 4.967% | 4.838% | -0.130 (p 0.0001) |
| tuning UNLV (ISRI) | 2.908% | 2.763% | -0.145 (p 0.0001) |
| NOD clean pages | 1.006% | 0.928% | -0.078 (p 0.05) |
| BnL lines (reader a1220e5) | 1.806% | 1.782% | -0.024 (p 0.67) |
| Tapuscorpus lines (reader a1220e5) | 8.307% | 8.325% | +0.019 (p 0.85) |

Its costs: page reading 1.72 times slower on one core (2.55 -> 4.40 s per
historical page with the language model) and 1.31 times slower in wall
time on 12 cores (1.81 times the CPU); the model file grows from 8.8 to
10.3 MB, past the 8 to 10 MB ceiling the scaling sweep names. This
comparison changes the recipe as well as the input height, so it does not
show that 48 pixels pay for themselves: sw13-r2 (6,000 steps) and full-a13r
(16,500 steps), both 32 pixels with this recipe, decide that.

Sealed historical holdout (first look, reader 0aaae06): fa13-gt4w2 12.493%
-> full-a17 11.394% (-1.099, CI -1.228 to -0.976, p 0.0001); Tesseract's
script models 16.38%.

Confidence floor rechecked for full-a17 (scratch readers on 0aaae06,
against 0.7): 0.65 is worse (historical tuning +0.119, UNLV +0.028, NOD
+0.045, BHL 0.000); 0.75 is mixed (historical -0.030, NOD -0.032, BHL
+0.013, UNLV +0.037, p 0.18). 0.7 stays.

## Where vd-sbb's omissions come from (full-a17)

With full-a17 and 0aaae06, vd-sbb omissions cost 1.72 points against
Tesseract's 1.03. Most of the large regions are reading order, not lost
text. On durrgeda 35 the eight lines beside a large initial are their own
PAGE region, placed after the body text in the answer key; ocrz reads them
in place. On durrgeda 13 and berirev 50 the margin notes ("II. Petr.",
"Corall.") are merged into the body lines' boxes and read inline, where the
answer key puts each paragraph's notes after it (berirev 50: 56 lines
against 33 read). Page CER is plain edit distance, so text in the wrong
place costs about twice its length wherever it lands: splitting the notes
into their own column, read before or after the body, would cost about the
same. A gain needs margin-note blocks found and placed after the paragraph
beside them. That conflicts with the rule that keeps an index's page-number
column with its names, which a note column must be told apart from (notes
are in smaller type and their lines do not line up with the body's rows).
Geometry on berirev 50 (layout overlay, reader 0aaae06): the notes stand
in a column about 4 line heights wide left of the body, separated from it
by 10 to 45 pixels, less than a word space on some rows, so no gutter rule
sees them; and the dark scan border beyond them is ink, so the column does
not reach the block's edge (columnBeside's `edge`) either. Every body box
starts at the border (x 1 to 47) and takes the notes in. A rule needs to
find the note column from rows rather than columns: ink beside the body's
left margin on rows that are offset from the body's rows, in smaller type,
then place each note block after the paragraph it stands beside (here
"Corall. Corallina." after the paragraph ending "safft.", the rest at the
page's end).

## Accented letters composed before scoring (4cf8d5a)

The historical answer keys store about 3,500 accented letters decomposed:
é, à, ù as e, a, u and a combining acute or grave (1,386), õ, ã as o, a and
a combining tilde (2,123). ocrz and Tesseract print the precomposed letter,
so plain edit distance charged each correct one two edits; the error
classes showed them as "diacritics é -> é". normalize-page-text now
composes Latin letters canonically. On the folded historical answer keys
it matches ICU's NFC on 1,008 of 1,009 pages (the other differs only in a
Greek accent outside the Latin table). Rescored from the same readings,
folded historical tuning:

| Engine | before | after |
|---|---|---|
| Tesseract script models | 16.921% | 16.542% |
| ocrz fa13-gt4w2, reader 0aaae06 | 12.686% | 12.253% |
| ocrz full-a17, reader 0aaae06 | 11.173% | 10.796% |

All three drop by 0.38 to 0.43 points, so comparisons made before this fix
stand; only their absolute levels were too high. Every number above this
section was scored without composition. After composition, 4,382
characters (0.39%) of the folded, normalized
historical answer keys are outside the class set and cannot be read at
all: ẽ (1,073), the Tironian et ⁊ (965), a combining tilde over a letter
without a precomposed form (q̃, p̃: 660), ɇ (269), superscript i and r (400)
and ꝰ (131), most of them on setaf-vingle. Adding them is a class-set and
training change.

## Height alone at 6,000 steps (sw17-r2 against sw13-r2)

Both from scratch with the full-a17 recipe, the same trainer, seed and
reader, differing only in architecture (17: 48-pixel input; 13: 32). Scored
before composition (4cf8d5a), which shifts both alike:

| Set | sw17-r2 (48 px) | sw13-r2 (32 px) | 32 px costs |
|---|---|---|---|
| historical tuning (reader 0aaae06) | 11.720% | 12.780% | +1.060 (p 0.0001) |
| BnL lines | 1.974% | 2.255% | +0.281 (p 0.0001) |
| NOD lines | 1.041% | 1.107% | +0.066 (p 0.04) |
| Tapuscorpus lines | 8.621% | 9.156% | +0.536 (p 0.0001) |

At this length the taller input pays on every set. Whether it still does
after 16,500 steps is full-a13r's question.

## Very large type: Balzac 1624 (ocr17)

Balzac's Lettres (ocr17, 26 pages, scans 4267 by 6848) hold about 20 lines
a page in type about 170 px tall, and read as fragments ("e tIO", "n On";
681 of ocr17's garbled edits with full-a17). Read at half size, the same
page comes out clean. The first line-height estimate, the plain median of
row runs in 16 strips, is 31 px there (60 at half size), from many short
runs that cover few rows (7% of the inked rows). It sets the cap for
removing large components (4 times it, so letters taller than 124 px are
erased) and for the refined estimate (117 against about 168). Taking the
larger of the plain and the region-capped weighted median for the first
estimate always (ocrz-lhmax, with full-a17) fixes Balzac (-1,362 edits,
11 pages better, none worse) but moves 485 tuning pages either way and
costs BHL +0.065 (p 0.0001); BHL plates with a weighted median four or
more times the plain one got worse (+2,013 edits). Neither that ratio, the
short runs' share of rows nor page size (154 other pages are 6,000 px or
more and read well) tells Balzac apart. Not changed.

Laying the page out with both estimates and keeping the layout whose line
boxes take in more of the page's dark pixels (Otsu) does not tell them
apart either (2026-11-02, layout at 0af6f7c): Balzac 0059 0.835 plain
against 0.993 larger, 0067 0.828 against 0.994 (larger right); Piscium
0045 0.743 against 0.220 (plain right); but Miroir Psalmes 0087 0.773
against 0.904, desRoches 6 0.332 against 0.984 and Piscium 0049 0.117
against 0.485 pick the larger estimate where it reads worse: oversize
boxes take in the pictures with the text.

The real training lines cannot teach these marks either:
tools/prepare-gt4histocr refuses lines with characters outside the class
set, so the GT4HistOCR sample (39,657 files, 872,923 label characters) has
none. Adding classes would let it keep those lines on the next preparation,
besides needing synthetic fonts with the glyphs; it is a new architecture
(every model's output layer changes) and a new full run, which needs its
own GPU approval.

## Height alone at 16,500 steps (full-a17 against full-a13r)

full-a13r repeats full-a17 exactly (from scratch, 16,500 steps, batch 800,
the same recipe, trainer, seed and data) at architecture 13, the 32-pixel
input. It trained in 2 h 29 min (17 h 55 min CPU, 9.7 GiB peak, about
1,700 lines/s, half full-a17's time); final held-out CER 5.42% against
full-a17's 4.87%. Both read by the reader at 0aaae06 with the o7m10q4l16
language model, scored with composition (4cf8d5a):

| Set | full-a17 (48 px) | full-a13r (32 px) | 32 px costs | at 6,000 steps |
|---|---|---|---|---|
| historical tuning (folded) | 10.796% | 11.354% | +0.558 (p 0.0001) | +1.060 |
| historical tuning (raw) | 15.741% | 16.016% | +0.275 (p 0.0001) | |
| BHL | 4.838% | 5.020% | +0.183 (p 0.0001) | |
| tuning UNLV (ISRI) | 2.763% | 2.760% | -0.003 (p 0.97) | |
| NOD clean pages | 0.928% | 0.962% | +0.035 (p 0.60) | |
| BnL lines (reader a1220e5) | 1.782% | 1.928% | +0.146 (p 0.006) | +0.281 |
| NOD lines (reader a1220e5) | 1.012% | 1.032% | +0.019 (p 0.81) | +0.066 |
| Tapuscorpus lines (reader a1220e5) | 8.325% | 8.339% | +0.014 (p 0.89) | +0.536 |

Longer training closes most of the gap: clean modern print and typescript
no longer gain from the taller input, while historical print, BHL and BnL
still do.

Sealed historical holdout, one look at this question. The full-a17 run of
14:50 was scored before composition, so both models were read again with
the same reader and scoring: full-a17 11.311%, full-a13r 11.487% (32 px
costs +0.176, CI 0.079 to 0.271, p 0.0003). The holdout gain is a third of
the tuning gain: 1.5% fewer errors.

Against fa13-gt4w2, the 32-pixel fine-tune it would replace, full-a13r
reads historical tuning pages -0.899 (12.253 -> 11.354), UNLV -0.148 and
NOD -0.043 better, BHL +0.053 and BnL lines +0.122 worse, at the same
speed and size.

Decision: the 48-pixel input does not pay for itself. On unseen
historical pages it removes 1.5% of errors for 1.72 times the reading time
on one core, twice the training time and a 10.3 MB model past the 8 to 10
MB ceiling. full-a13r becomes the reference model and architecture 13 the
architecture for the next full runs; full-a17 is kept as the more accurate,
slower option. Models are not shipped yet, so this is easy to reverse if a
mode that trades speed for accuracy is wanted.

## A decorated initial, read two ways (durrgeda 35)

The page opens its first paragraph with an ornate J about 450 px tall
(five body lines), drawn as a white outline over dark filigree in a dark
square. Reader 0aaae06 with full-a13r fails it twice. Layout cuts the
initial into the five body lines beside it, and each slice is read as a
junk prefix ("SSID Nem meiner", "oia zubetreten", "n von", "hen auf", "ALL
Maj."); the answer key has "JNdem meiner". Cropped by hand (395 x 450 px)
and given to read-line alone, the initial reads "a" (with or without the
language model), or "E" with 40 px of white padding (empty with the
language model). Squashed to the 32 px input, the white outline that
defines the letter is under a pixel wide and the filigree becomes gray
texture, so a larger line input alone is unlikely to help. A fix needs the
initial found as one object before lines are cut, a reader for it at a
resolution that keeps its outline, and the first word as context: the
language model and lexicon can score each candidate letter against
"?Ndem". The same page also loses the "Abdanckung." heading and most of
"Hoch- und Wohlgebohrne/" in display type.

### The initial's filigree erased with it (adopted on tuning)

Large-component removal already erased the J's frame (409 x 391 px, far
over four times the first line-height estimate of 16), but the white
outline cuts its filigree into about 216 separate text-sized pieces, which
joined the body lines' bands. Erasing every small component wholly inside
a solid large component's box (its own ink covering a tenth of the middle
half of the box) gained historical tuning -0.056 (p 0.055), but cut text
columns where an L-shaped picture's box covers the text beside it (UNLV
bus 8731_001 +145, NOD a056 +97), erased letters inside display capitals'
boxes (durrgeda 35's heading capitals hold 2 to 12 pieces each), and would
have erased a catchword inside a scan shadow's box. The adopted rule: a
piece goes with a solid component that keeps clear of the page edge when
the component's ink stands beyond it on at least three of its four sides
(along the piece's middle row and column) and the component encloses at
least 20 such pieces; specks (at most 3 px across) anywhere in its box go
too, since one at the J's corner stretched the top line's box back over
it. Four sides is too strict: the leaves of the J's ornamented top edge
stand above the frame. Against reader 0aaae06 with full-a13r: historical
tuning 11.354 -> 11.290 (-0.064, p 0.013; CesiLAn 21 -216, berirev 51 -85,
durrgeda 49 -85), BHL +0.005 (p 0.20; Piscium plate labels drawn inside
fish engravings are lost: 0045 +56, 0049 +65, 0053 +37), UNLV -0.005
(mag 8098_073 -145), NOD -0.012 (h011 -84, j013 +32). Layout time on one
thread is unchanged (Piscium 0049 0.48 s, durrgeda 35 0.73 s).
Holdout (one look, reader at 0af6f7c): hp-a13r-comp 11.487 -> 11.415
(-0.073, CI -0.166 to 0.031, p 0.15), the same direction and size as on
tuning but not significant alone; kept. Later layout changes are judged
against this reader (hp-dcenc4).

## Escalating low-confidence lines from 32 to 48 pixels (measured, not built)

A scratch reader (not committed) printed every line box's confidence (the
mean top-class probability over non-blank frames, which read-page drops
below 0.7), stroke-noise flag, width and reading; historical tuning was
read with full-a13r (32 px) and full-a17 (48 px) through the 0af6f7c
layout, and pages were composed taking the 48 px line wherever the 32 px
confidence was under a threshold (drop rules applied to whichever line is
kept). All 32 px reproduces the shipped reading (11.290%); all 48 px is
10.747%.

| Threshold | 48 px share of line width | CER |
|---|---|---|
| 0.80 | 14.2% | 11.177% |
| 0.85 | 17.0% | 11.144% |
| 0.90 | 26.3% | 11.056% |
| 0.93 | 44.3% | 10.907% |
| 0.95 | 67.9% | 10.804% |
| 0.97 | 91.9% | 10.730% |
| 0.98 | 97.6% | 10.735% |

Single-thread time on 21 sample pages: layout and loading 20.4 s, 32 px
page reading 37.3 s (16.9 s recognition), 48 px 60.7 s (40.3 s, 2.4x). A
cascade costs the whole 32 px pass plus 48 px on the escalated share, so
at each threshold it lands on or just below the straight line between the
two models (14%: 42.9 s for 11.177% against 11.160% on the line; 26%:
47.9 s for 11.056% against 11.044%), and past about 58% it costs more than
reading everything at 48 px. Taking whichever line is read more
confidently gives 10.787%, worse than 48 px alone. Line confidence does not
find the lines where 48 px helps; the gain is spread across lines. A
cheaper first pass (24 px) would need a better escalation signal to be
worth training.

The lexicon signal does no better. The scratch reader also counted the
letters of each line's words (two or more letters) that the lexicon does
not know: escalating lines with over half their letters unknown re-reads
15.9% of line width for 11.213%, over 0.4 re-reads 24.5% for 11.146% (27%
of the 48 px gain for a quarter of the lines, about what random lines
would give), and adding it to confidence (under 0.9, or over 0.6 unknown:
33.9%, 11.043%) gives nothing over confidence alone. Historical spelling
makes most words unknown even when read correctly ("Wohlgebohrnen Herrn
Herrn Friederichen": 25 of 35 letters). Neither signal finds where the
larger input helps, so no 24 px first pass is worth training for a
cascade; the two models stand as separate points (32 px fast, 48 px more
accurate at 1.63x the single-thread page time).

### A gutter rule for margin notes (not adopted, parked)

berirev 50's notes stand 11 px from the body (pixel columns 468-478 carry
at most 27 ink pixels over 1,850 rows; line height 48, word space 29), too
narrow for narrowGutter (a word space) and in a column four or five line
heights wide whose far side is the scan border, so no gutter rule cut it.
durrgeda 13's notes (right margin) have no gutter down the block at all:
body lines end near x 1608 and notes start near 1633, but other lines and
headings run past. A trial rule (marginNoteGutter, in a stash) cut a run of
nearly empty columns (within narrowAllowance) from a fifth of a line
height to under columnGap wide, when the side measured up to the first
columnGap-wide run (columnEdge, so the border beyond is left out) was a
note column of 3 to 8 line heights, not inked on nine tenths of the rows,
beside at most three quarters of the text's inked rows, with median ink
bands (bands under a quarter line height left out as specks) at most 0.9
of the text's (or of the line height where the text's bands merge), in a
region at least 12 line heights tall; the text was read before its notes.
berirev 50 went from 587 to 176 edits, with the body clean and the notes
after it. Against reader 0af6f7c (dcenc4), three versions:

| Version | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| any region, type against line height | +0.064 (p 0.44) | +1.880 | +2.652 | +2.796 |
| regions of 12+ lines, type against the text's | -0.153 (p 0.03) | +0.687 | +0.852 | +1.364 |
| note column 3+ line heights | -0.081 (p 0.22) | +0.291 | +0.348 | +0.783 |

The rule cuts ordinary text on modern pages: hanging list numbers ("1.",
"IV.", NOD h040: digits have no descenders, so their bands look like
smaller type), and lines ended short (NOD h043, UNLV doe3 0147_022, BHL
Conchologia 0377). Requiring note ink on rows the text leaves blank (a
quarter of the rate at large) kills berirev 50 too: its notes sit on the
body's rows nearly as often as hanging numbers do. A note rule needs a
better sign of notes than band height and row offset, for example the
notes' own x-height against the text's, or text on the other side that is
justified to a straight edge while the notes are ragged.

## Two models averaged frame by frame (scratch reader, historical tuning)

A scratch reader (not committed) runs a second model of the same
architecture on each line crop and averages the two models' per-frame
log-softmax before confidence and decoding (0af6f7c layout, LM
o7m10q4l16). Historical tuning, MUFI-folded:

| Reader | CER |
|---|---|
| full-a13r (32 px) | 11.290% |
| sw13-r2 (32 px, 6,000 steps, same recipe) | 12.364% |
| full-a13r + sw13-r2 | 11.032% (-0.258, p 0.0001) |
| full-a13-q8 (32 px, older recipe) | 18.526% |
| full-a13r + full-a13-q8 | 13.279% (+1.989) |
| full-a17 (48 px) | 10.796% |
| full-a17 + sw17-r2 (48 px, 6,000 steps) | 10.521% (-0.275, p 0.0001) |

A partner a little weaker than the main model helps (both pairs gain about
a quarter point); one far weaker (18.5%) only dilutes it. Cost is the sum
of the two models' recognition (21 sample pages on one thread: 16.9 s per
32 px model, 40.3 s per 48 px model, layout and loading 20.4 s), so the
32 px pair (about 54 s, 11.03%) lies just above the straight line between
32 and 48 px alone (10.90% at 54 s), and the 48 px pair (about 101 s,
10.52%) is the most accurate reading so far. Full-length partners trained
with other seeds should do better; each needs a GPU run.
A third partner of the older recipe (sw13-h32, 21.479% alone) takes the
pair from 11.032% to 12.411%: partners need to be of similar strength.

### Language-model weight with one model and with the pair

The default weight (0.22) was tuned on BnL lines with an older model. With
full-a13r it is too high, and the pair wants it lower still. Normalization is not the
reason: renormalizing each averaged frame (a scratch reader with logSoftmax
after the mean) reads exactly as plain averaging on all four sets at 0.22,
as it must, since it adds the same constant to every class in a frame and
every path crosses every frame. More likely the averaged frames are less
peaked where the models disagree, so the language model needs less weight
to settle those letters. Change in CER
points against full-a13r alone at 0.22 (historical tuning folded, BHL, UNLV
with the `~` wildcard, NOD col):

| Reader | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| full-a13r, weight 0.16 | -0.208 | -0.096 | -0.023 | -0.013 |
| full-a13r + sw13-r2, weight 0.22 | -0.258 | -0.058 | -0.058 | -0.025 |
| full-a13r + sw13-r2, weight 0.16 | -0.526 | -0.176 | -0.102 | -0.050 |
| full-a13r + sw13-r2, weight 0.12 | -0.626 | -0.211 | -0.108 | -0.046 |
| full-a13r, weight 0.12 | -0.265 | -0.125 | -0.018 | -0.013 |
| full-a13r, weight 0.08 | -0.197 | -0.128 | +0.018 | +0.002 |
| full-a13r + sw13-r2, weight 0.08 | -0.606 | -0.224 | -0.084 | -0.029 |

All significant except the pair at 0.22 on NOD (p 0.09), the single model
at 0.12 on NOD (p 0.07), and the single model at 0.08 on UNLV and NOD. The
bottom is 0.12 for both readers: at 0.08 the single model gives back its
UNLV and NOD gains and the pair loses on three sets of four. After the
power loss the reference was rebuilt (LM, reader at 21c1824, scripts in
corpus/cache/evaltools) and reproduced every set exactly, and the pair at
0.12 reproduced its earlier figures to the last digit.

Default changed to 0.12 after one holdout look at full-a13r alone (reader
21c1824): sealed historical pages 11.415% -> 11.298% (-0.117, p 0.0001),
sealed UNLV zones 4.483% -> 4.468% (-0.015, CI -0.029 to -0.001, p 0.035).

### A full-length partner (full-a13s32, seed 32)

full-a13s32 is full-a13r's recipe with seed 32, trained the full 16,500
steps (held-out 5.38% against 5.42%). Alone, both at the old weight 0.22, it reads slightly worse than
full-a13r (+0.107 historical, +0.080 BHL, +0.042 UNLV, all p 0.003 or
lower; +0.029 NOD, p 0.28). Paired with full-a13r, against full-a13r alone at the new
default weight 0.12:

| Reader | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| full-a13r alone, 0.12 | 11.025% | 4.900% | 2.737% | 0.938% |
| + full-a13s32, 0.12 | 10.409% (-0.617) | 4.844% (-0.057) | 2.703% (-0.034) | 0.884% (-0.054) |
| + sw13-r2, 0.12 | 10.664% | 4.814% | 2.647% | 0.904% |

All of the full-a13s32 pair's gains are significant (p 0.009 or lower). At
weight 0.22 the same pair gains less and loses on BHL (+0.024). Against the
sw13-r2 pair, the full-length partner is better on historical (-0.256) but
worse on BHL (+0.030) and UNLV (+0.057), both significant: the 6,000-step
partner contributes something on modern print that the full-length one does
not. A three-model reading is the next test.

### Three 32 px models

full-a13r + full-a13s32 + sw13-r2 at weight 0.12 keeps both partners'
gains: it is the best 32 px reader on every set measured so far.

| Reader | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| full-a13r alone | 11.025% | 4.900% | 2.737% | 0.938% |
| + full-a13s32 | 10.409% | 4.844% | 2.703% | 0.884% |
| + sw13-r2 | 10.664% | 4.814% | 2.647% | 0.904% |
| + both | 10.304% | 4.776% | 2.649% | 0.898% |

Against the full-a13s32 pair the trio gains -0.105 historical, -0.068
BHL and -0.054 UNLV (all p 0.0001), with NOD flat (+0.014, p 0.98).
Against the sw13-r2 pair it gains -0.361 historical and -0.038 BHL
(p 0.0001), with UNLV (+0.003) and NOD (-0.006) flat. Against one model it
gains -0.722, -0.124, -0.088 and -0.040 (NOD p 0.16). The third model costs
a third more recognition time than a pair, so the speed side is measured
against the 48 px reader before any default changes. A fourth model
(full-a13s33, seed 33, full length) tests whether the gains keep coming.

### A 48 px pair that reads worse than either model

full-a17 + full-a17s32-12k (seed 32, 12,000 steps, held-out 4.85%) read
the historical tuning pages at 22.93%, against about 10.8% for either model
alone. Each model alone reads a sample page cleanly; the pair drops letters
throughout ("D PLVS A TIL" for "DE PLVS GRAND TRAVAIL"). The suspected
cause is CTC timing: two models of one architecture can learn to emit each
character at different frames, and the frame average then lets blank win
where each model had a character. The 32 px partners and sw17-r2 happened
to share their main model's timing. Scoring of the pair was stopped after
the historical set.

A per-frame dump of one BnL line (best non-blank class per frame) shows
the cause is not a constant lag. full-a17s32-12k places its peaks up to
about five frames away from full-a17's, earlier on some letters and later
on others, and places word spaces differently; the best single shift (0)
matches 28 peaks, against 44 for sw17-r2, whose peaks sit where
full-a17's do. A 48 px line has more frames per letter than a 32 px one,
so an independently trained model has more room to fire elsewhere inside
the letter. Shifting each partner by its best whole-line offset (tried in
the reader, up to 3 frames) leaves the pair as broken. Frame averaging
therefore needs partners that keep the main model's timing; partners that
do not would need fusion over readings instead of frames, scoring each
model's reading under the others by the CTC forward sum, which does not
depend on the alignment.

With the three 32 px models, the whole-line shift changes 52 to 93 lines
per set and moves the totals by 0.005 points or less, in both directions
(historical +0.002, BHL -0.003, UNLV +0.002, NOD +0.005); not adopted.

### Four 32 px models, and three full-length ones

full-a13s33 (seed 33, full length, held-out 5.44%) added as a fourth model
(full-a13r + full-a13s32 + sw13-r2 + full-a13s33, weight 0.12), and in
place of sw13-r2 (three full-length models):

| Reader | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| three (with sw13-r2) | 10.304% | 4.776% | 2.649% | 0.898% |
| four | 10.164% (-0.139) | 4.757% (-0.019) | 2.649% (-0.001) | 0.855% (-0.043) |
| three full-length | 10.206% (-0.098) | 4.814% (+0.038) | 2.687% (+0.038) | 0.879% (-0.019) |

The fourth model gains on historical (p 0.0001), BHL (p 0.0002) and NOD
(p 0.04), with UNLV flat. Without the 6,000-step partner, the full-length
seeds gain on historical but lose on BHL and UNLV (p 0.0005 or lower):
sw13-r2 (same recipe and seed as full-a13r, trained 6,000 steps) brings
something on modern print that more full-length seeds do not. A
6,000-step partner of another seed (sw13s35-6k) is queued to test whether
that is short training or the shared seed.

### Time against accuracy: 32 px ensembles and the 48 px model

22 historical tuning pages (every 48th of the sorted list), one thread
pinned to one core, warm process (ocrz-bench-pages at b436406, with the
FMA kernel), the LM at weight 0.12, CPU seconds averaged over two
alternating rounds (training ran on the GPU meanwhile). Accuracy as
scored on the four tuning sets; differences against the 48 px model,
p from ocrz-paired.

| Reader | CPU, 22 pages | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|---|
| full-a13r (32 px) | 35.7 s | 11.025% | 4.900% | 2.737% | 0.938% |
| full-a17 (48 px) | 64.0 s | 10.495% | 4.781% | 2.761% | 0.967% |
| two 32 px (+ full-a13s32) | 57.5 s | -0.086 (p 0.03) | +0.062 (p 0.0001) | -0.058 (p 0.20) | -0.083 (p 0.0001) |
| three 32 px (+ sw13-r2) | 81.1 s | -0.191 (p 0.0001) | -0.005 (p 0.75) | -0.112 (p 0.0006) | -0.069 (p 0.01) |
| four 32 px (+ full-a13s33) | 110.4 s | -0.331 (p 0.0001) | -0.025 (p 0.13) | -0.112 (p 0.0004) | -0.112 (p 0.0001) |

Each further 32 px model costs about 23 s on these pages; layout,
decoding and loading about 12 s. The pair is faster than the 48 px model
and better on historical print and NOD but worse on BHL; three models are
at least as good as 48 px on every set at 1.27 times its time; four at
1.72 times. Loading four models takes 0.2 s.

### Every score's inputs recorded, and an audit of the comparisons above

Each score now keeps a record of what produced it (tools/eval-inputs, schema
ocrz-eval-inputs/1): the reader's content hash and its full read settings
(`ocrz read-settings`, defaults filled in), the model, partners in order and
language model by hash, the pages, truth, scorer and scoring scripts as
content trees, and any other choice as a named parameter. tools/eval-compare
lists every input that differs between two runs, and with `--vary KEY` fails
unless KEY is the only thing that differs. The tuning-set scripts write
their score files only when scoring completes, and refuse to reuse readings
whose record does not match the run.

Before backfilling records for the kept runs, every kept score file was
rescored from its readings with the final scripts and a pinned scorer: all
36 historical (folded and raw), 18 BHL, 16 UNLV and 16 NOD files reproduced
exactly. Records were then rebuilt from the session's command log (70, each
noting how it was rebuilt). Checking each documented comparison against
them found one confound: the 0.6 confidence floor had been read on b436406
and compared with the four models read on 21c1824. The seed-32 sentence
above also mixed weights; its figures were in fact a clean comparison at
0.22, and the wording now says so.

### Four models on b436406; confidence floor 0.6 and 0.8; a fifth model

The four models (full-a13r + full-a13s32 + sw13-r2 + full-a13s33, weight
0.12, floor 0.7) read on b436406 give the same text on every line of all
four sets as on 21c1824 (0 lines differ), so the FMA kernel does not change
what an ensemble reads. Each row below differs from that baseline only in
what its first column names (eval-compare --vary):

| Reader | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| four models, floor 0.7 | 10.164% | 4.757% | 2.649% | 0.855% |
| floor 0.6 | +0.102 (p 0.0001) | +0.003 (p 0.58) | +0.004 (p 0.61) | +0.108 (p 0.0001) |
| floor 0.8 | +0.357 (p 0.0001) | +0.029 (p 0.01) | +0.188 (p 0.0001) | -0.011 (p 0.48) |
| + full-a13s34 (fifth) | +3.248 | +2.301 | +0.759 | +0.638 |
| sw13s35-6k in place of sw13-r2 | +0.218 | +0.236 | +0.097 | +0.088 |
| + sw13s35-6k (fifth) | +0.104 | +0.099 | +0.038 | +0.037 |

The last three rows are all p 0.0001. The floor stays at 0.7 with four
models. full-a13s34 (seed 34, full length, held-out 5.50%) breaks the
ensemble much as the 48 px seed pair did, most likely for the same
reason (not yet checked with a frame dump): an independently trained seed
shares the main model's CTC timing only by chance (seeds 32 and 33 did). sw13s35-6k (seed 35, 6,000 steps, held-out 6.75% against
sw13-r2's 6.52%) loses in both places, which points to sw13-r2's shared
seed (and so its shared start and timing) rather than short training. Partners
that keep full-a13r's timing by construction are fine-tunes of full-a13r
itself; the next screen trains those (2,000 steps from full-a13r, seeds 36
and 37, a matched control against real_fraction 0.3 with heavier line
damage), scoring each alone and the seed-36 control as a fifth model.

### Screen: anneal fine-tunes of full-a13r, and a fine-tuned fifth model

2,000-step fine-tunes of full-a13r (16,500 -> 18,500 steps, the tail of
the cosine schedule, lr about 1.3e-4), full-a13r's recipe with data seeds
36 and 37: a control, and an anneal with real_fraction 0.3 and heavier line
damage (ink_spread and ink_erosion 0.3, low_resolution 0.5, bleed 0.35,
curl 0.35). Reader b436406, weight 0.12; anneal against its own seed's
control (eval-compare --vary model):

| Anneal against control | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| seed 36 | -0.085 (p 0.0001) | -0.047 (p 0.0001) | +0.041 (p 0.0001) | -0.028 (p 0.33) |
| seed 37 | -0.232 (p 0.0001) | -0.067 (p 0.0001) | -0.049 (p 0.003) | -0.008 (p 0.50) |

Against full-a13r alone (11.025 / 4.900 / 2.737 / 0.938), ft13-ann-s37 is
-0.113 / -0.119 / -0.039 / -0.023, all significant (p 0.05 or lower);
ft13-ann-s36 is -0.233 historical with the rest not significant. The
controls themselves move historical by -0.148 (seed 36) and +0.119 (seed
37): fine-tuning seed alone is worth about 0.1 point there, so single-seed
screens on historical need both seeds. Adopted under the program's rule:
historical and BHL gain on both seeds, UNLV splits.

The seed-36 control as a fifth model (quad + ft13-ctl-s36): -0.055
historical (p 0.0001), -0.008 BHL (p 0.02), -0.009 UNLV (p 0.006), NOD
0.000. A fine-tune keeps its parent's timing, as expected, and gains a
little; it stays close to its parent, so it adds less than an independent
seed that happens to share the timing (full-a13s33 as a fourth model:
-0.139 historical).

Next: anneal every ensemble member from its own weights (each keeps its
own timing), and partners from full-a13r's starting weights with other
data (--init-seed, 1f851fe), which may keep the timing while differing
more than a fine-tune.

### Screen: same start with other data (--init-seed), and a 6,000-step fine-tune

Two candidate partners, both meant to keep full-a13r's timing: si13-d39-6k
starts from the same weights as sw13-r2 and full-a13r (--init-seed 31) but
draws its training data with seed 39 (6,000 steps, held-out 6.71% against
sw13-r2's 6.52%); ft13-ctl6k-s38 is a 6,000-step fine-tune of full-a13r
(16,500 -> 22,500 steps, data seed 38, full-a13r's recipe, held-out 5.44%).
Reader b436406, weight 0.12; alone against full-a13r alone (one-b436), as a
fifth model and in place of sw13-r2 against the quad (quad-b436):

| Run | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| si13-d39-6k alone | +0.826 (p 0.0001) | +0.116 (p 0.0001) | +0.163 (p 0.0001) | +0.063 (p 0.0002) |
| quad + si13-d39-6k | +0.254 (p 0.0001) | +0.126 (p 0.0001) | +0.088 (p 0.0001) | +0.060 (p 0.0001) |
| si13-d39-6k in place of sw13-r2 | +0.344 (p 0.0001) | +0.239 (p 0.0001) | +0.147 (p 0.0001) | +0.125 (p 0.0001) |
| ft13-ctl6k-s38 alone | -0.091 (p 0.0001) | -0.005 (p 0.85) | -0.063 (p 0.001) | +0.012 (p 0.94) |
| quad + ft13-ctl6k-s38 | -0.072 (p 0.0001) | -0.021 (p 0.0001) | -0.017 (p 0.0002) | +0.001 (p 0.87) |

The same start is not enough: with other data from step 0 the model loses
on every set, alone and in either ensemble place, and as a partner it hurts
the quad more than its weakness alone explains, the sign of timing that no
longer matches. sw13-r2 shares full-a13r's data seed as well as its start,
so its usefulness as a partner most likely comes from that shared stream
(not checked with a frame dump). --init-seed stays in the trainer as a
tested option but is not pursued for partners.

The longer fine-tune helps: ft13-ctl6k-s38 alone beats full-a13r on
historical and UNLV, and as a fifth model gains on three sets (NOD flat),
more than the 2,000-step control did (-0.055 / -0.008 / -0.009). Next: a
matched anneal at 6,000 steps with a second seed of both (series-6k.sh),
and ft13-ctl6k-s38 as the quad's main model in place of full-a13r.

### Every ensemble member annealed from its own weights (quad-ann)

Each partner annealed as ft13-ann-s37 was from full-a13r, from its own
weights so it keeps its own timing: ann-s32 from full-a13s32 and ann-s33
from full-a13s33 (16,500 -> 18,500 steps), ann-sw13r2 from sw13-r2 (6,000
-> 8,000, so its tail runs at about 2.4e-4 against 1.3e-4); data seed 37,
real_fraction 0.3 and the heavier line damage. Synthetic held-out CER rises
with the heavier damage (6.86%, 6.68%, 8.00%; ft13-ann-s37 6.95%), as it
did for ft13-ann-s37 against its control's 5.34%, so it says nothing about
real pages here. Reader b436406, weight 0.12, against the quad (quad-b436:
10.164 / 4.757 / 2.649 / 0.855):

| Run | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| ft13-ann-s37 as main, original partners | -0.071 (p 0.0001) | -0.042 (p 0.0001) | -0.011 (p 0.09) | -0.001 (p 0.76) |
| all four annealed (quad-ann) | -0.281 (p 0.0001) | -0.083 (p 0.0001) | +0.008 (p 0.63) | -0.006 (p 0.31) |

quad-ann reads historical tuning at 9.883% and BHL at 4.673%, the best
four-model results so far, at the quad's reading time (same architecture,
same number of models). Annealing the partners adds about three times what
annealing the main model alone does on historical. Adopted under the
program's rule: two sets gain, none loses significantly. The partner
anneals are one seed each; the main model's anneal held on two seeds.
quad-ann becomes the base for later ensemble comparisons.

### 6,000-step fine-tunes: anneal on two seeds, and the 6k control as main or fifth model

Matched 6,000-step fine-tunes of full-a13r (16,500 -> 22,500), data seeds
38 and 39: controls on full-a13r's recipe and anneals with real_fraction 0.3
and the heavier line damage. Reader b436406, weight 0.12.

| Run | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| ft13-ctl6k-s38 alone, against full-a13r | -0.091 (p 0.0001) | -0.005 (p 0.85) | -0.063 (p 0.001) | +0.012 (p 0.94) |
| ft13-ctl6k-s39 alone, against full-a13r | +0.235 (p 0.0001) | +0.126 (p 0.0001) | +0.037 (p 0.0004) | +0.024 (p 0.01) |
| ft13-ann6k-s38 against its control | -0.085 (p 0.0008) | -0.053 (p 0.0001) | +0.072 (p 0.0001) | +0.008 (p 0.98) |
| ft13-ann6k-s39 against its control | -0.287 (p 0.0001) | -0.144 (p 0.0001) | -0.047 (p 0.0001) | +0.008 (p 0.93) |
| ft13-ann6k-s38 alone, against full-a13r | -0.176 (p 0.0001) | -0.058 (p 0.0001) | +0.009 (p 0.51) | +0.020 (p 0.04) |
| ft13-ann6k-s39 alone, against full-a13r | -0.052 (p 0.05) | -0.019 (p 0.01) | -0.010 (p 0.47) | +0.032 (p 0.21) |
| ft13-ctl6k-s38 as the quad's main model | -0.058 (p 0.0001) | -0.004 (p 0.64) | -0.009 (p 0.49) | +0.014 (p 0.26) |
| quad-ann + ft13-ctl6k-s38, against quad-ann | -0.003 (p 0.80) | +0.002 (p 0.51) | -0.012 (p 0.002) | +0.024 (p 0.83) |

The control's gain at seed 38 was the fine-tuning seed: seed 39 loses on
every set, a spread of 0.33 points on historical between two seeds of the
same recipe. The anneal again beats its control on historical and BHL on
both seeds, with UNLV split, as at 2,000 steps, and it ends no better than
the 2,000-step anneals (ft13-ann-s36 -0.233, ft13-ann-s37 -0.113 historical
against full-a13r): 2,000 steps are enough. On top of quad-ann a fifth
model adds only UNLV -0.012, not worth a quarter more recognition time.
Longer fine-tunes are not pursued; next, a second seed for the partner
anneals (series-ann36.sh), since quad-ann was adopted on one.

### Second seed for the partner anneals (quad-ann36)

The same partner anneals with data seed 36 (ann36-s32, ann36-s33,
ann36-sw13r2; held-out 7.15%, 6.82%, 8.12%), with ft13-ann-s36 as main.
Reader b436406, weight 0.12:

| Run | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| quad-ann36 against quad-b436 | -0.233 (p 0.0001) | +0.009 (p 0.48) | +0.029 (p 0.02) | 0.000 (p 1.0) |
| quad-ann36 against quad-ann | +0.048 (p 0.0004) | +0.093 (p 0.0001) | +0.022 (p 0.04) | +0.006 (p 0.38) |

The historical gain holds on the second seed (-0.281 and -0.233); the BHL
gain does not (-0.083 and +0.009), and seed 36 costs UNLV 0.029. Annealing
the whole ensemble is a historical-print gain on both seeds and roughly
neutral elsewhere. quad-ann (seed 37) stays the base, the better of the two
on every set; picking it among two seeds on the tuning sets is a mild
selection, so its margin over the original quad is probably a little
optimistic, and only a holdout look would settle that.

### How close the f32 kernel runs to peak (before int8)

A scratch single-thread benchmark of src/nn/gemm.zig (ReleaseFast,
x86_64_v3, one pinned core of the 64-core Zen 2 development machine, best of
15) at architecture 13's shapes for a 32 x 800 line:

| GEMM | M | K | N | ms | GFLOP/s |
|---|---|---|---|---|---|
| conv1 | 48 | 9 | 25,600 | 0.38-0.58 | 38-58 |
| conv2 | 96 | 432 | 6,400 | 5.1 | 103 |
| conv3 | 144 | 864 | 1,600 | 3.7 | 108 |
| conv4 | 144 | 1,296 | 1,600 | 5.7 | 105 |
| conv5 | 192 | 1,296 | 800 | 3.7 | 108 |
| temporal (each of two) | 384 | 1,920 | 200 | 3.0 | 99 |
| output | 200 | 384 | 200 | 0.3 | 98 |

About 104 GFLOP/s overall, about 25 ms of GEMM per line with both temporal
layers. Two 256-bit FMA pipes give 32 single-precision FLOP a cycle, so the
kernel runs at roughly 75-95% of peak depending on the clock it holds
(3.5-4.3 GHz). Only conv1 (K = 9) is far from peak, and it is 2% of the
work.

What int8 can gain therefore depends on the machine. This CPU has AVX2 but
no VNNI. By published instruction tables (not measured here), its 8-bit
multiply-add (vpmaddubsw) does twice the multiply-accumulates of an f32 FMA
per instruction, but it needs a second instruction to widen to 32 bits, and
activations would have to be quantized each layer. So expect at most about
1.3-1.5x on this machine. Machines with an int8 dot product (arm64 sdot,
x86 VNNI) do four times the f32 rate per instruction and are where int8
pays. The macOS arm64 target is the case worth building it for, measured
there.

## Adoption rule, amended (SCS 2026-11-04)

The paired test asks whether a difference would survive another sample of
test lines; it does not ask whether another training run would reproduce
it. Tonight's controls put that run-to-run spread at 0.27-0.33 points on
historical tuning (ft13-ctl-s36 against -s37; ft13-ctl6k-s38 against -s39,
which beat and lost to full-a13r at p 0.0001 each), larger than most of the
effects screened. The rule is now:

1. A training change (recipe, schedule, data) needs two training seeds,
   each scored against its own matched control: same seed, start, trainer
   and step count, without the change.
2. A set counts as a gain only when both seeds gain on it significantly
   (paired line test, p < 0.05). The effect reported is the two-seed mean.
3. Changes are measured relative to the errors that remain: r = ln(B/A),
   printed by cmp4 as 100 r percent with its interval (the points interval
   over A). Removing a given share of errors counts the same at 10% as at
   1%, and near 100% accuracy r is almost the change in the log-odds of
   reading a character right. A set whose two-seed mean is a significant
   loss of more than 1% relative blocks adoption. cmp4 marks LOSS OVER 1%
   on each single comparison that crosses the bound.
4. Decoder, layout and reader settings involve no training. One run and
   the line test remain the right check for them.
5. Choosing the better of two seeds' models is a model choice, not
   evidence for the recipe. Only the holdout judges a model we ship.

In points, tonight's quad-ann36 looked like a large historical gain with
negligible losses elsewhere. In relative terms the historical gain is
-2.32%, BHL is +0.19%, and UNLV is +1.09%, a flagged loss. The 6,000-step
fifth model's NOD loss (+0.024 points) is +2.79%, larger in relative terms
than the historical gain.

Standing under the amended rule:

- Annealing the main model (2,000 and 6,000 steps) passes on historical and
  BHL (both seeds against matched controls).
- Annealing the whole ensemble (quad-ann) does not qualify yet: there are
  no matched controls for the partners (2,000 more steps without the
  heavier damage), and BHL does not replicate. Historical holds on both
  seeds. Partner controls are queued after the curriculum runs.
- The curriculum runs already follow it: two seeds, each against the
  same-seed full run, with the caveat of the earlier trainer build.

### The loss gate as non-inferiority, pooled over seeds (SCS 2026-11-04)

Rule 3 above required a significant loss before a set blocked adoption,
which a small set cannot show. NOD (322 pages, about 4,200 errors) passed a
fifth model that made it 2.79% worse (95% CI -1.18% to +9.76%, p 0.83). The
gate now asks the opposite question: a set passes only when its data rule
out a loss larger than the set's margin, that is, when the upper end of the
95% interval of the relative change is under the margin.

- Margin: 1%, or the set's resolution where that is wider. The resolution is
  measured as the median relative half-width of the 95% interval over 15
  model comparisons made today. Results: historical 0.38%, BHL 0.33%, UNLV
  0.99%, NOD 2.06%. So the margin is 1% for historical, BHL and UNLV, and
  2.5% for NOD.
- Two seeds are pooled before testing (ocrz-paired with several A/B pairs,
  cmp4 --and). Each line's counts are summed over the runs, so the CERs are
  the runs' mean. The lines stay the resampling unit, so the interval holds
  the line sampling only. The spread between training runs is handled by
  requiring both seeds to gain (rule 2), not by the interval.
- The NOD noise variants (blur, weak ink, watermark, scribbles, ink stains;
  bilevel blur, weak ink, salt and pepper) join as a fifth set (nodxeval).
  Each page's counts are summed over the eight variants, so the 322 pages
  stay the unit and the variants do not pose as independent text. Its
  margin starts at 1%, to be checked against its measured resolution.

Two cases under the new gate:

| Pooled comparison | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| 2,000-step anneal against control, seeds 36 + 37 | -1.45% (to -1.13%) | -1.17% (to -0.92%) | -0.15% (to +0.37%) | -1.94% (to +0.64%) |
| quad-ann + quad-ann36 against the original quad | -2.56% (to -2.23%) | -0.80% (to -0.25%) | +0.68% (to +1.61%), loss not ruled out | -0.35% (to +0.82%) |

The main model's anneal passes every gate. The ensemble anneal fails the
UNLV gate and still lacks matched partner controls (series-ctl.sh).

### Audit: earlier training adoptions under the amended rule

Eleven training changes were adopted in this file; only the main-model
anneal passes the amended rule as it stands. Every recipe screen was a
2,000-step fine-tune of full-a13 (the older recipe), so "matched" means the
same seed and start; whether the trainer build matched is unclear. The
adoptions that fail and still matter, most at stake first:

| Adoption (in full-a13r's recipe unless noted) | Fails on |
|---|---|
| GT4HistOCR real lines | UNLV loses on both seeds (+0.056 p 0.029, +0.060 p 0.025, about +2% relative); the adopted weight-2 version has one seed |
| The combined recipe (sw17-r2, so full-a13r) | one seed; never matched at full length or at 32 pixels |
| Architecture 13 | one seed, against ft-expanded rather than a matched control |
| long_s 0.3 | BHL and UNLV never scored; Tapuscorpus +0.135 on seed 32 |
| letter_spaced 0.03 with upper_fraction 0.15 | historical and BHL never scored; tested only as a pair |
| typewriter_strikes 0.5 | UNLV significant on one seed only (p 0.13 and 0.0001); historical and BHL never scored |
| quad-ann (ensemble base, not recipe) | no partner controls; UNLV loss not ruled out |
| Freie Fraktur faces at weight 2 | one seed |
| Straight quotes for typewriter faces (sampler) | NOD +0.062 (p 0.0001), about +4.4% relative, over NOD's 2.5% margin |

The relative figures are arithmetic on the recorded points. The older
adoptions recorded in real-scan-accuracy.md (framing off, selection-v1
fonts, the 45 books, real_fraction 0.1 with BnL lines, small_caps 0.1) are
audited in the next section. About 30 reader, layout, decoder and LM-weight changes are
exempt.

Where the screen models still exist, the never-scored sets can be scored
without training. Second seeds are cheap for the fine-tune screens (about
25 minutes each) and expensive for the full-length recipe and architecture
(about 2.5 hours a run).

### Audit: the older adoptions in real-scan-accuracy.md

These training changes predate this file. Each was tested on one seed (31), and the four tuning sets did not exist yet.

| Change | Evidence then | Status today |
|---|---|---|
| Unframed training lines and tight crops | Recipe ablations on BnL validation. Framing cost 10.2 points on the run-2 recipe (8.79% to 18.99%) and 9.1 on the full recipe (7.69% to 16.82%). Tight crops gained 4.3 points (13.12% to 8.79%). | One seed, but each effect is at least 13 times the run-to-run spread measured today (0.27-0.33 points). No rerun needed. |
| Architecture 1 kept over 2 and 3 | Differences within a reseed (0.15 points), or gains on synthetic lines only | Not an adoption. Superseded by architecture 13. |
| Polarity 0.5 | Adds a capability: inverted lines went from 83% to 6% (run 5 against run 6a). Ordinary BnL lines cost 0.39 points (5.57% to 5.96%, about +6.8% relative). | The cost was accepted. It was never tested at a lower rate or on the tuning sets. |
| BnL antiqua real lines, real_fraction 0.1 | BnL validation went from 5.96% to 2.15% (run 6a against 6b). But the training lines come from the same newspaper pages as validation. Out of source, one page went from 4.78% to 5.02%. | The in-source gain overstates the effect. Never scored on historical, BHL, UNLV or NOD. |
| Expanded font selection (selection-v1) | NOD -0.24 points (p < 1e-4, about -7.8% relative). BnL within noise. Fine-tunes ft-current against ft-expanded. | One seed. |
| The 45 English books | Not an adoption: they are the incumbent. Run 7 (117 books) changed fonts and books at once. | Separating the two is the open "separate fonts from books" item. |
| small_caps 0.1 | ftsc-10: detection recall rose from 0.49 to 0.83, misreads fell from 40% to 17%, real sets unchanged | Not in full-a13r's recipe (small_caps 0). Part of the open default-model decision. |
| Born-digital PDF lines | Rejected (BnL +0.173) | Not adopted |

Next, the five surviving models (run5, run6a, run6b, ft-current, ft-expanded) are rescored on the four tuning sets with today's reader (series-aud2.sh, CPU only). Each pair has one seed, so this shows whether today's sets see a loss, not whether a gain replicates. A second seed is worth its GPU time only where the rescoring shows a loss or leaves a gain in doubt. The polarity and real-line pairs are from-scratch runs at architecture 1, which took about 80 minutes each at the time.

#### Rescoring on the four tuning sets (2026-11-04)

Reader b436406 at LM weight 0.12, seed 31 only. The table gives the relative change, with the 95% interval of the relative change and p.

| Change | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| Polarity 0.5 (run5 to run6a) | +0.02% (-0.42% to +0.46%, p 0.91) | -0.46% (-0.92% to +0.02%, p 0.055) | +0.35% (-1.22% to +1.84%, p 0.66) | **+8.71%** (+3.65% to +15.11%, p 0.0002) |
| BnL real lines (run6a to run6b) | -46.58% (p 0.0001) | -16.93% (p 0.0001) | -6.66% (p 0.0001) | -22.18% (p 0.0001) |
| Expanded fonts (ft-current to ft-expanded) | -2.65% (p 0.0001) | -5.93% (p 0.0001) | -1.35% (-3.17% to +0.27%, p 0.12) | -8.76% (p 0.0001) |

- **BnL real lines:** the gain holds out of source, on all four sets. The historical (-47%), NOD (-22%) and BHL (-17%) changes are far beyond the run-to-run spread measured for from-scratch runs (0.27-0.33 points on BnL validation, about 5-6% relative). UNLV's -6.7% is about that spread, so it alone would not settle the question, but it is not a loss. The change passes on effect size, as framing and crops did, without a second seed. The in-source BnL figure overstated the gain, but not its direction.
- **Expanded fonts:** gains on historical, BHL and NOD, and UNLV rules out a loss. The two seeds of each audit screen differ by up to 0.9% relative on historical, 1.2% on BHL and 5.3% on NOD. So the historical and BHL gains are well beyond seed noise; the NOD gain is not. The ingredient is already in the recipe and no set shows a loss, so a second seed would only confirm keeping it. None is queued.
- **Polarity 0.5:** no gain on any of the four sets, as expected, since none of them has inverted text. NOD shows a significant loss (+8.71%, one seed). The capability it buys is real (inverted BnL lines at 83% CER without it, 6% with it, run 6). The trade is therefore the polarity rate, not whether to train on inverted lines at all.

A second seed of the arch-1 pair would only re-measure an old architecture. Instead, series-pol.sh screens polarity 0.2 in today's recipe: 2,000-step fine-tunes of full-a13r on seeds 36 and 37, against ft13-ctl-s36/37 (polarity 0.5). They are scored on the four sets, nodx, and a new sixth comparison, inv: the 1,015 inverted BnL validation lines read one line each (evaltools/inveval). A lower rate is adopted only if NOD gains on both seeds and inv rules out a loss over its margin.

The inverted-line scorer reproduces run 6's contrast under today's reader: run5 reads inv at 79.63%, run6a at 4.54%, and full-a13r at 1.85%. The controls read 1.86% (s36) and 1.80% (s37), and the anneals 1.80% and 1.77%. Over five comparisons among these models, the median 95% half-width is 2.7% relative (about 0.05 points), so inv cannot resolve 1%. Under the rule's resolution clause, as for NOD, inv's margin is 3%. A loss of that size is 0.05 points, against the 75-point capability polarity training adds. A fine-tune starts from a model that already reads inverted lines, so it may understate how much capability a lower rate gives up over a full run. A pass therefore calls for a from-scratch confirmation before the recipe changes. The screen queues behind the ingredient ablations.

### Matched controls for the ensemble anneal (2026-11-04)

Each partner (full-a13s32, sw13-r2, full-a13s33) was continued 2,000 steps on its anneal's seed without the heavier damage, for seeds 37 and 36. The controls are ctl37-* and ctl36-*, and the main model's control is ft13-ctl-s3N. Each control quad was scored against its anneal quad (series-ctl.sh). Relative change, with the 95% interval of the relative change in brackets:

| quad-ann against its control | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| Seed 37 | -2.46% (p 0.0001) | -0.96% (p 0.0001) | -1.05% (p 0.075) | -3.93% (p 0.17) |
| Seed 36 | -1.89% (p 0.0001) | -0.61% (p 0.0001) | +0.37% (p 0.20) | -0.35% (p 0.74) |
| Pooled | -2.17% (to -1.90%) | -0.80% (to -0.46%) | -0.34% (to +0.19%) | -2.09% (to +0.34%) |

Both seeds gain on historical and BHL. Every set rules out a loss beyond its margin, so the ensemble anneal passes the amended rule.

The earlier verdict, that BHL does not replicate and a UNLV loss is not ruled out, compared the anneal with the original quad. That comparison credited the anneal with whatever the 2,000 extra steps do by themselves. The controls show those steps cost UNLV against quad-b436: +1.31% on seed 37 (p 0.0001) and +0.71% on seed 36 (p 0.13). The seed-36 control also costs BHL (+0.80%, p 0.0004). The heavier damage recovers those losses rather than causing them.

Whether quad-ann replaces quad-b436 is a model choice, not a recipe question (rule 5). Against quad-b436, UNLV is still not ruled out as a loss over 1% (pooled +0.68%, upper end +1.61%). That choice belongs with the pending default-reader decision, and the holdout judges it.

### NOD noise variants as a fifth set (nodx, 2026-11-04)

nodxeval read full-a13r (one-b436) and the four 2,000-step main-model fine-tunes (seeds 36 and 37, anneal and control) on the eight NOD noise variants. It summed each page's counts over the variants (series-nodx.sh).

| Model | 03 col blur | 04 col weak | 06 col wm | 07 col scrib | 08 col ink | 09 bin blur | 10 bin weak | 11 bin snp | nodx |
|---|---|---|---|---|---|---|---|---|---|
| full-a13r | 11.65% | 3.85% | 1.28% | 2.89% | 14.40% | 57.18% | 1.16% | 1.34% | 11.72% |
| ft13-ctl-s36 | 11.15% | 3.86% | 1.29% | 2.85% | 14.42% | 57.10% | 1.12% | 1.28% | 11.63% |
| ft13-ann-s36 | 11.21% | 3.96% | 1.32% | 2.78% | 14.36% | 57.17% | 1.13% | 1.21% | 11.64% |
| ft13-ctl-s37 | 11.24% | 3.80% | 1.22% | 2.90% | 14.34% | 57.37% | 1.14% | 1.43% | 11.68% |
| ft13-ann-s37 | 11.37% | 3.75% | 1.26% | 2.82% | 14.37% | 56.65% | 1.12% | 1.21% | 11.57% |

- **Resolution:** the median relative half-width of the 95% interval over these five comparisons is about 0.30%, against 2.06% for NOD color alone. The eight variants are the same pages and text, but their errors differ enough to tighten the interval. The 1% margin stands.
- **Caveat:** bilevel blur (09) reads at about 57% and supplies about 60% of nodx's errors. The set is therefore mostly a measure of reading badly blurred bilevel scans. A change that helps only the other seven variants moves nodx little. Per-variant CERs stay in the record for that reason.
- **Anneal against control, pooled over seeds 36 and 37:** -0.45% (95% CI -0.67% to -0.24%). This rules out a loss, but the gain is not on both seeds: seed 36 gives 11.641% against 11.634%, while seed 37 gives 11.568% against 11.680%. So nodx does not count as a gain for the anneal under rule 2.

### Audit rescoring: four recipe screens on all four sets (2026-11-04)

The long_s, letter_spaced, upper_fraction and typewriter_strikes screens are 2,000-step fine-tunes of full-a13 against fa13-tw, on seeds 31 and 32. They were rescored on the four tuning sets with today's reader, b436406 at LM weight 0.12 (series-aud.sh). The table gives the relative change on each seed, with p; then the pooled change, with the upper end of its 95% interval in brackets.

| Screen | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| long_s 0.3 | -10.31% (0.0001), -9.83% (0.0001); -10.07% | -0.53% (0.001), -0.81% (0.0001); -0.67% | -0.95% (0.012), -1.96% (0.0007); -1.47% | +0.09% (0.95), +3.65% (0.23); +1.81% [+5.24%] |
| letter_spaced 0.03 | -2.82% (0.0001), -1.96% (0.0001); -2.39% | -1.82% (0.0001), -2.99% (0.0001); -2.39% | -1.17% (0.21), -3.58% (0.0001); -2.37% | -4.25% (0.005), +0.20% (0.98); -2.04% [+1.81%] |
| upper_fraction 0.15 | -0.39% (0.0001), -0.09% (0.36); -0.24% | -0.73% (0.0001), -0.85% (0.0001); -0.79% | -1.28% (0.0001), -1.07% (0.0007); -1.18% | -2.30% (0.002), +2.99% (0.46); +0.29% [+3.68%] |
| typewriter_strikes 0.5 | +0.85% (0.0001), +0.29% (0.0006); +0.57% [+0.70%] | -0.22% (0.015), -0.18% (0.094); -0.20% | -1.14% (0.001), -1.70% (0.0001); -1.44% | -1.43% (0.075), +1.65% (0.97); +0.00% [+3.03%] |

Verdicts under the amended rule:

- **letter_spaced 0.03 passes.** It gains on historical and BHL on both seeds, and every set rules out a loss beyond its margin.
- **long_s 0.3 passes on three sets.** It gains on historical (about 10%), BHL and UNLV on both seeds. Two sets had never been scored, and now gain.
- **upper_fraction 0.15 passes on three sets.** It gains on BHL and UNLV on both seeds.
- **typewriter_strikes 0.5 passes on three sets.** It gains on UNLV on both seeds. It loses on historical on both seeds, but the pooled loss is under the 1% margin (upper end +0.70%).
- **NOD blocks the last three.** Its point estimates are near zero (+1.81%, +0.29%, +0.00%), but none of the intervals rules out a loss over 2.5%.
- **The NOD gate is too strict.** Pooled half-widths in these screens run from 2.4% to 3.0%, wider than the 2.06% median used to set the margin. With a 2.5% margin, a change that does nothing to NOD fails the gate most of the time. Two possible remedies: score these screens on nodx (series-audx.sh, queued), or enlarge NOD. Either way, SCS decides what the gate requires.

The two screens still on one seed, Freie Fraktur faces and the GT4HistOCR real lines, are tested by ablation from today's recipe (series-abl.sh). Each is dropped from full-a13r for 2,000 steps on seeds 36 and 37, against the existing ft13-ctl-s36/37 controls: same start, steps and trainer build (21c1824). Their original driver and trainer build no longer exist, so a second seed of the original screens could not have been matched. The ablation asks whether each ingredient still earns its place in the shipped recipe. It does not measure its value from scratch.

### Training luck is missing from the pooled loss gate (proposal, 2026-11-04)

ocrz-paired resamples test lines, so its interval covers which lines were read, not how training landed. Two seeds are two draws of training luck, and the pooled interval does not see their disagreement. Five two-seed experiments so far (the four audit screens and the anneal against its controls) give per-seed standard deviations of the effect beyond line noise (measured below). These are smaller than the spread between two independent retrainings (about 0.3 points, roughly 3% on historical), because matched controls share the start and the seed.

Pooled over two seeds, training luck alone gives 95% bands of about ±0.5% (historical and BHL), ±1.1% (UNLV) and ±2.6% (NOD). On historical that is about four times the line-sampling half-width the gate uses (about 0.13%). The both-seeds rule protects gains; losses go through the pooled interval, where this term is missing.

Proposal, pending SCS: widen each pooled interval by a per-set training-noise term, estimated by pooling the between-seed spread over all two-seed experiments (random effects) and refined by each new one. Effects: typewriter_strikes on historical (pooled +0.57%, upper end +0.70%) would move to an upper end near +1.1% and fail; letter_spaced still passes; NOD at 2.5% could not pass at all, which adds to the case for nodx as the NOD gate.

Measured (2026-11-05). For each experiment and set, the two seeds' relative effects differ by d, and each has a line-sampling standard error (its 95% half-width over 1.96). The training variance per seed is estimated as the mean over experiments of d²/2 minus the mean line variance (method of moments). Fine-tunes: the four audit screens and the anneal, five experiments. From scratch: the curriculum, one experiment.

| Set | Training SD per seed, fine-tunes | Line SE per seed | Training-only 95% band, two seeds pooled | Combined pooled half-width (with line sampling) | From scratch, one experiment |
|---|---|---|---|---|---|
| Historical | 0.38% | 0.17% | ±0.52% | about ±0.57% | 4.73% |
| BHL | 0.37% | 0.16% | ±0.51% | about ±0.55% | about 0 |
| UNLV | 0.77% | 0.57% | ±1.07% | about ±1.3% | about 0 |
| NOD | 1.90% | 2.16% | ±2.64% | about ±4.0% | about 0 |

Five experiments estimate each fine-tune SD only to within a factor of about two; the from-scratch column is one experiment and says only that historical can swing by several percent. With the combined half-width, a change with no true effect can still pass historical and BHL at 1%. UNLV at 1% cannot pass for any change near zero, and NOD at 2.5% cannot pass at all. If the rule's resolution clause ("1%, or the set's resolution where that is wider") is applied to the combined half-width, UNLV's margin would become about 1.5% and NOD's about 4.5%. That is SCS's call.

Applied to the screens so far (pooled estimate plus the combined half-width): letter_spaced still passes historical, BHL and UNLV, and its NOD upper end moves to about +2.6% against 2.5%. typewriter_strikes fails historical (upper end about +1.1%). The anneal's UNLV upper end moves to about +0.85% and still passes. The curriculum's historical upper end, with the from-scratch estimate, is several percent.

### Curriculum: damage ramp over the first third, two seeds (2026-11-05)

Full 16,500-step runs on full-a13r's recipe, with every damage probability at 1/3 of its default from step 0, 2/3 from step 2,750 and the default from 5,500 (series-cur.sh, trainer b5a84b0). Controls: full-a13r (seed 31) and full-a13s32 (seed 32), same recipe and seeds with damage shuffled from the start, trained with an earlier trainer build. Lone models (no partners), reader b436406. Relative change, with p, then pooled with its 95% interval:

| | Historical | BHL | UNLV | NOD |
|---|---|---|---|---|
| Seed 31 (cur-s31 against full-a13r) | -4.07% (0.0001) | -0.45% (0.027) | -2.37% (0.0001) | -1.18% (0.58) |
| Seed 32 (cur-s32 against full-a13s32) | **+2.64%** (0.0001) | -0.29% (0.16) | -1.66% (0.011) | +0.21% (0.87) |
| Pooled | -0.65% (-1.08% to -0.20%) | -0.39% (-0.66% to -0.08%) | -2.01% (-2.79% to -1.24%) | -0.42% (-2.87% to +1.97%) |

Under the rule as written, the curriculum passes: UNLV gains significantly on both seeds, and every pooled interval rules out a loss beyond its set's margin. The historical result shows why that is not enough. The two seeds disagree by 6.7% relative, both significantly. Seed 32 loses 2.6% on historical, beyond the 1% margin, yet the pooled interval reads as a significant gain. This is the training-luck gap in the pooled gate (previous section), and it is larger for from-scratch runs than the fine-tune estimate there (about 0.4%). One pair cannot say whether the seed-32 loss belongs to the curriculum or to seed 32, but it cannot be ruled out either.

Verdict: held, not adopted, until SCS decides the training-luck question. Under the proposed training-noise term, the historical interval from these two seeds alone would span several percent and could not rule out a 1% loss. The controls also used an earlier trainer build, which the reader's input record does not capture. nodx for the pair is queued (series-curx.sh).

### Audit screens on nodx (2026-11-05)

nodxeval for the four screens and their fa13-tw controls (series-audx.sh). Relative change on nodx per seed (31, 32), with p, then pooled with the upper end of its 95% interval:

| Screen | Seed 31 | Seed 32 | Pooled [upper end] |
|---|---|---|---|
| long_s 0.3 | -0.42% (0.005) | -0.62% (0.0001) | -0.53% [-0.31%] |
| letter_spaced 0.03 | **+0.90%** (0.003) | **-0.84%** (0.0001) | +0.04% [+0.52%] |
| upper_fraction 0.15 | +0.42% (0.003) | +0.37% (0.001) | +0.40% [+0.61%] |
| typewriter_strikes 0.5 | -0.02% (0.85) | +0.34% (0.0007) | +0.16% [+0.30%] |

- **With nodx as the NOD gate and the rule as written,** all four screens pass. long_s also gains on nodx on both seeds. upper_fraction costs nodx about 0.4% on both seeds, inside the 1% margin.
- **Training luck shows on nodx too.** letter_spaced moves nodx by +0.90% on one seed and -0.84% on the other, both significant. Over the five fine-tune experiments (these four and the anneal, whose nodx seeds gave +0.06% and -0.96%), nodx's training SD per seed is about 0.6%. That makes the training-only band for two pooled seeds about ±0.9%, three times nodx's line-sampling resolution.
- **With the proposed training-noise term,** nodx upper ends become about: long_s +0.4%, letter_spaced +0.9%, upper_fraction +1.3%, typewriter_strikes +1.1%. long_s and letter_spaced pass. upper_fraction fails, and so does typewriter_strikes, which also fails historical.

All four are already in full-a13r's recipe. If SCS adopts the training-noise term, the follow-up is a drop ablation of upper_fraction and typewriter_strikes, as series-abl.sh does for Fraktur and GT4HistOCR, not a new screen.

### Ablations: Freie Fraktur fonts and GT4HistOCR lines dropped from full-a13r (2026-11-05)

2,000-step fine-tunes of full-a13r (16,500 to 18,500) without the Freie Fraktur font list (abl-fk) or without the GT4HistOCR real lines (abl-g4), seeds 36 and 37, against ft13-ctl-s36/37: same start, seeds, steps and trainer build, with everything kept (series-abl.sh). B drops the ingredient, so a loss for B is a gain for keeping it. Relative change of B against A per seed, with p, then pooled with its 95% interval: **Caveat:** each ablation removes the ingredient for only the last 2,000 steps from a model that already learned from it. It measures roughly what the model forgets in that stretch, not what a full run without the ingredient gives; the historical gain of keeping GT4HistOCR may be understated, and the UNLV cost may differ either way. The full-run answer comes from the factorial screen below.

| | Historical | BHL | UNLV | NOD | nodx |
|---|---|---|---|---|---|
| No Fraktur, s36 | +0.92% (0.0001) | +0.44% (0.017) | +1.82% (0.0001) | -0.11% (1.0) | -0.47% (0.0002) |
| No Fraktur, s37 | -0.76% (0.0004) | +1.37% (0.0001) | -2.02% (0.0001) | +2.67% (0.098) | +0.29% (0.093) |
| No Fraktur, pooled | +0.07% (-0.22 to +0.34) | +0.92% (+0.61 to +1.28) | -0.07% (-0.55 to +0.44) | +1.27% (-1.18 to +3.46) | -0.09% (-0.28 to +0.09) |
| No GT4HistOCR, s36 | +5.52% (0.0001) | +0.67% (0.0001) | -2.57% (0.0001) | +1.67% (0.076) | -0.51% (0.0001) |
| No GT4HistOCR, s37 | +4.54% (0.0001) | +0.64% (0.0001) | -1.02% (0.0001) | +3.30% (0.0001) | +0.17% (0.053) |
| No GT4HistOCR, pooled | +5.03% (+4.68 to +5.38) | +0.65% (+0.41 to +0.87) | -1.77% (-2.63 to -0.96) | +2.53% (+1.17 to +3.98) | -0.17% (-0.33 to -0.02) |

- **Freie Fraktur fonts:** keeping them gains BHL on both seeds (pooled 0.9%). On historical and UNLV the two seeds disagree in sign, both significantly, and the pooled changes are near zero. Keeping the fonts passes the rule as written: a gain on both seeds, and no pooled loss beyond a margin when read from the keeping side (historical -0.07%, UNLV +0.07% with upper end +0.55%, nodx +0.09% with upper end +0.28%). Kept. It is odd that the Fraktur fonts help English BHL and not the mostly-Fraktur historical pages; the historical seed disagreement (+0.92% against -0.76%) says that set cannot see the effect in 2,000 steps.
- **GT4HistOCR lines:** keeping them gains historical by about 5% and BHL by about 0.65%, both on both seeds, and NOD on seed 37. They cost UNLV about 1.8% on both seeds (upper end 2.6%), which fails the UNLV loss gate if adding them were the change. Dropping them fails too, by a 5% historical loss on both seeds. Neither direction passes the rule, which has no way to weigh a large gain on one set against a smaller loss on another. GT4HistOCR stays in the recipe provisionally, pending SCS's call on such tradeoffs (keeping the incumbent when both directions fail would be a tiebreak the rule never stated, and it favors older one-seed choices). Its UNLV cost is real and now measured. The way to recover it is a smaller GT4HistOCR share, which needs per-directory real-line shares in the trainer (the open item under PDF lines).

These two experiments also add to the training-noise estimate. Over seven fine-tune experiments (the four audit screens, the main-model anneal against its control, and these two ablations), the per-seed training SD is: historical 0.68%, BHL 0.39%, UNLV 1.49%, NOD 1.41%, nodx 0.59%. Two pooled seeds then give combined half-widths of about ±0.97% (historical), ±0.59% (BHL), ±2.2% (UNLV), ±3.4% (NOD) and ±0.85% (nodx). That is larger than the five-experiment estimate for historical and UNLV. At these sizes, two seeds cannot hold a 1% loss margin on historical or UNLV even for a change with no effect. Four seeds would bring historical to about ±0.69% and UNLV to about ±1.6%.

Curriculum on nodx (series-curx.sh): seed 31 -0.25% (p 0.25), seed 32 +1.38% (p 0.0001), pooled +0.58% (upper end +0.88%). It passes nodx's 1% gate as written, but seed 32 again loses beyond the margin on its own, as on historical. The verdict stands: held pending the training-luck decision. With the seven-experiment fine-tune noise (nodx ±0.85% for two seeds), the pooled upper end would be about +1.4%, a fail, and from-scratch noise is likely larger still.

### Effects ledger and the first factorial screen (fac1, 2026-11-05)

SCS (2026-11-05): track cross-set tradeoffs as data, so that clusters of results favoring certain content can be traced to shared design decisions (multivariate regression), and run more experiments to find which inputs, or combinations, improve the outputs; do things most correctly to get the best data.

- **Ledger:** docs/experiments/effects.tsv holds one row per experiment, training seed and set: both CERs, the relative change 100 ln(B/A) with its interval, p and the line count. tools/effects-add appends rows from the scored per-line files and refuses holdout files, duplicates, and experiments whose design factors are not in docs/experiments/factors.tsv. Every two-seed experiment so far and the three older one-seed pairs are backfilled.
- **fac1:** sixteen from-scratch runs (architecture 13, 16,500 steps, full-a13r's recipe, one trainer build b5a84b0, seeds 101-116) in a 2^(8-4) resolution IV design (docs/experiments/fac1-design.tsv; generators E = BCD, F = ACD, G = ABC, H = ABD). Factors, each at the current recipe or the change: polarity 0.2 instead of 0.5; upper_fraction 0.06 instead of 0.15; no typewriter strikes; no long s; no letter-spaced titles; no Freie Fraktur fonts; no GT4HistOCR lines; the curriculum damage ramp. Main effects are clear of two-factor interactions (each is estimated from 8 runs against 8, all trained in full); two-factor interactions are aliased in groups of four.
- **Why from scratch:** the 2,000-step ablations and screens measure what a finished model forgets or picks up late, not what a full run learns. fac1 answers the GT4HistOCR, Fraktur, polarity and curriculum questions as full runs on one build, with training luck averaged over eight runs per level instead of two seeds.
- **Cost:** about 2.4 hours per run, about 39 GPU hours in all, scored on hist, BHL, UNLV, NOD, nodx and inv as each run finishes (series-fac1.sh, queued after the polarity screen).
- **Analysis:** tools/factorial-effects reads each run's per-line scores, takes the log of corpus CER per run and set, and reports each main effect and aliased two-factor chain as 100 times the difference in mean log CER between the +1 and -1 runs. Its margin is t(0.975, m/3) times Lenth's pseudo standard error over the m contrasts, so it reflects run-to-run training luck rather than line sampling alone.

## Adoption rule, amended again (SCS 2026-11-05)

SCS decided the four open questions:

1. **NOD gate:** nodx (the eight NOD noise variants, resolution about 0.3%) is the NOD loss gate; NOD color is reported but informational, until NOD is enlarged.
2. **Training luck:** margins scale with each set's own noise. Each loss gate's upper end adds the set's per-seed training SD (tools/training-noise, from the two-seed fine-tune experiments in the effects ledger) over the number of pooled runs, in quadrature with the line-sampling half-width. Each set's margin is the larger of its base (1%; inv 3%, its line resolution) and what a two-seed comparison can resolve on that set, rounded up to a half percent. A margin of one training SD would be smaller than a two-seed interval (about 1.4 SD), so nothing could pass it; the resolution form is the workable version of SCS's "1 SD given the set". As of eight experiments: historical, BHL and nodx 1%; UNLV 2.5%; inv 3%; NOD 3.5% (informational). The SDs, and so the margins, are re-derived as the ledger grows; every cmp4 line prints the SD it used.
3. **Cross-set tradeoffs:** historical print is the primary target. A historical gain that is significant on both seeds, and at least twice another set's pooled loss, outweighs that loss. Each use is flagged in the notes.
4. **Readers:** every reader configuration (one model at 32 px, ensembles of two to four, 48 px) stays available with its measured speed and accuracy, so users choose by their own priorities. SCS expects most to choose the most accurate.

cmp4 implements 1 and 2 through tools/adoption-gate (tested). As first committed, cmp4 applied the fine-tune SD to every comparison, including from-scratch pairs, whose luck is far larger; see the correction below. cmp4 now requires --start fine-tune|scratch, and a class and set whose luck rests on fewer than three two-seed experiments get no loss gate.

### Every two-seed verdict under the amended rule

Pooled relative change of B against A, with the gate's upper end including training luck in brackets (eight-experiment SDs). For the ablations, the rows read from the keeping side (control against the ablation).

| Change (B against A, pooled) | Historical | BHL | UNLV | nodx |
|---|---|---|---|---|
| aud-ls | -10.07% [-9.08%] | -0.67% [-0.10%] | -1.47% [+0.56%] | -0.53% [+0.26%] |
| aud-lsp | -2.39% [-1.47%] | -2.39% [-1.78%] | -2.37% [+0.13%] | +0.04% [+0.94%] |
| aud-up15 | -0.24% [+0.65%] | -0.79% [-0.24%] | -1.18% [+0.83%] | +0.40% [+1.19%] **fails** |
| aud-strk | +0.57% [+1.46%] **fails** | -0.20% [+0.35%] | -1.44% [+0.56%] | +0.16% [+0.94%] |
| anneal, main model | -1.45% [-0.52%] | -1.17% [-0.59%] | -0.15% [+1.84%] | -0.45% [+0.34%] |
| anneal, quads | -2.17% [-1.25%] | -0.80% [-0.17%] | -0.34% [+1.66%] | n/a |
| keep Fraktur fonts | -0.07% [+0.85%] | -0.92% [-0.30%] | +0.07% [+2.05%] | +0.09% [+0.88%] |
| keep GT4HistOCR | -5.03% [-4.08%] | -0.65% [-0.07%] | +1.77% [+3.87%] **fails** | +0.17% [+0.95%] |
| polarity 0.2 | +0.63% [+1.53%] **fails** | +0.37% [+0.94%] | -0.55% [+1.40%] | -0.22% [+0.55%] |
| curriculum (from scratch) | -0.65% [no gate] | -0.39% [no gate] | -2.01% [no gate] | +0.58% [no gate] |

- **long_s 0.3, letter_spaced 0.03:** pass every gate; both gain on historical and BHL on both seeds. Kept.
- **upper_fraction 0.15:** costs nodx about 0.4% on both seeds (upper end +1.19%), while gaining BHL and UNLV on both seeds. Its historical gain is not on both seeds, so the priority rule does not apply. Going back to 0.06 would give up the BHL and UNLV gains, so neither direction passes. Unresolved: fac1 measures it from scratch.
- **typewriter_strikes 0.5:** loses on historical on both seeds (upper end +1.46%) while gaining UNLV on both. Historical is the primary target, so it fails, but removing it would give up the UNLV gain. Unresolved: fac1 measures it from scratch.
- **Ensemble anneal:** passes (quads and main model), with historical and BHL gains on both seeds. Whether it replaces quad-b436 is a model choice.
- **Freie Fraktur fonts:** keeping them passes, with a BHL gain on both seeds. Kept.
- **GT4HistOCR:** keeping it fails UNLV (+1.77%, upper end +3.87% against 2.5%). The priority rule applies: the historical gain (-5.03%, both seeds) is more than twice the UNLV loss. Kept, **flagged under rule 3**. The numbers come from a 2,000-step ablation; fac1 gives the full-run effect.
- **Polarity 0.2:** loses on historical on both seeds (+0.72% and +0.55%, p 0.0001 each; upper end +1.53%) while gaining UNLV on both seeds (about -0.55%). Rejected; polarity stays at 0.5. The inverted lines show no change (pooled +0.38%, line interval -1.32% to +2.27%; inv has no loss gate yet, its training luck resting on two experiments), and NOD shows none. The +8.7% NOD cost measured on the architecture-1 pair (run5 to run6a) does not appear in today's recipe as a fine-tune. fac1 tests polarity 0.2 from scratch.
- **Curriculum:** no verdict. The bracketed upper ends first published here (+0.34%, +0.22%, +0.06%, +1.40%) used the fine-tune SD on a from-scratch pair and were withdrawn the same day. From-scratch luck is unmeasured, and the one pair shows how large it is: historical -4.08% on seed 31 and +2.64% on seed 32, each line-significant, while the pooled line test reads a gain at p 0.0058. Not adopted; fac1 measures the damage ramp over eight runs per level.

### Correction: gates for from-scratch pairs, and the estimated SD (2026-11-05)

A review found that cmp4 applied the fine-tune training SD to from-scratch comparisons. A full run's luck is several times larger (the curriculum pair moved 4.7% per seed on historical against 0.64% for fine-tunes), so those gates looked far more certain than they were. The only from-scratch two-seed verdict was the curriculum's (above). The same review applies to gains: a pooled line test on two from-scratch seeds counts training luck as signal.

- **Fixed:** the gate is tools/adoption-gate, tracked and tested (18 checks, including mutations that reintroduce the borrowed SD, a one-experiment estimate, and a silent training-noise failure). It takes the comparison's start class with no default, uses that class's SD, and prints NO LOSS GATE where the class and set rest on fewer than three two-seed experiments (one experiment's estimate can floor at zero by chance: the curriculum alone gives BHL, UNLV and NOD a from-scratch SD of 0). It prints both ends of the luck-inclusive interval, so gains are checked against luck too. Every gain an adoption above rests on clears zero with luck included (its bracketed upper end is negative), and still does under the t correction below (long_s on BHL by 0.01%).
- **inv:** its luck rests on two experiments, so it has no gate until a third.
- **Open (SCS to decide):** the luck term multiplies an SD estimated from k experiments by 1.96, as if the SD were known. The standard correction uses t(0.975, k), 2.31 at k = 8. It raises the historical margin from 1% to 1.5% (resolution 1.06%) and leaves the others; recomputing all 64 fine-tune set verdicts, five flip from pass to fail, each by under 0.1%: nodx for letter_spaced (+1.06%), typewriter strikes (+1.07%), keeping Fraktur (+1.01%) and keeping GT4HistOCR (+1.08%), and BHL for polarity 0.2 (+1.02%). All five are fac1 factors, so no recipe changes before fac1 reports.
- **Power:** the margins sit close to what two seeds resolve (nodx 0.80% against 1%; historical 0.91% against 1%), so a change with no true effect passes only about 57% of the time on historical, 69% on nodx and 67% on UNLV (BHL 93%). Margins near the resolution are not a gate that a harmless change reliably passes; more seeds per screen (four halve the luck variance) would restore room.

The recipe matters only for the next production model, and the next GPU job, fac1, varies all four unresolved factors from scratch. So no tiebreak is needed for upper_fraction or typewriter_strikes before fac1 reports.
