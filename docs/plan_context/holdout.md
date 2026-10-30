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
typewriting only, so they say nothing about old books. ocrz's lead over
Tesseract on BHL (5.60% vs 6.64%) is a tuning-set figure, and it stays
unconfirmed until a historical-print holdout (books like BHL) is scored.

### Historical print (added 2026-10-28)

Chosen to cover the hard material, not to resemble BHL. The sources are in
docs/training_sources.md, and none overlaps the BHL volumes or NOD (NOD is
the Old Books set):

| Collection | Pages | What | Tesseract languages |
|---|---|---|---|
| ocrd-structure | 217 | OCR-D gt_structure_text: Fraktur, Schwabacher and antiqua, 1500-1900, mostly German, some Latin, English, French, Hebrew | deu_latf+deu+lat |
| gallica-16e, -17e, -18e | | Gallicorpora: French early-modern antiqua | fra |
| cremma-fra, cremma-lat | | CREMMA: 1500-1779 French and Latin print, abbreviations, some binarized | fra, lat |

They are imported with `tools/holdout-add-pages` (ground truth from
`tools/gt-page-text`) into `corpus/cache/holdout/pages/` and scored with
`tools/holdout-score NAME --suite pages`, whole pages, two ways:

- folded (the headline): `tools/fold-old-print` maps long s, r rotunda,
  superscript-e umlauts, ligature code points and the abbreviation forms of
  q and p to plain letters, and the double oblique hyphen to "-", on both
  truth and reading; quotation marks are folded too. Neither ocrz nor most
  Tesseract models can write those forms, so the comparison does not charge
  either engine for its character set.
- raw: as transcribed, which shows how far either is from a diplomatic
  transcription.

Tesseract is the opponent and gets its best chance. It reads each
collection with the languages above (psm 3) and also with the script models
(script/Fraktur+script/Latin); the comparison uses whichever of the two
scores better per collection. Picking the better configuration on the
holdout only helps Tesseract.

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

### Historical runs (2026-10-28, ledger lines 8-10)

968 pages, whole-page CER, folded (raw in parentheses):

| Collection | Tesseract, collection languages | Tesseract, script models | ocrz (e717aa2 build) |
|---|---|---|---|
| cremma-fra | 21.27% (21.88%) | 20.08% (20.82%) | 22.64% (23.13%) |
| cremma-lat | 30.67% (30.68%) | 25.88% (25.95%) | 36.38% (36.55%) |
| gallica-16e | 13.03% (13.74%) | 11.25% (11.99%) | 17.80% (18.35%) |
| gallica-17e | 18.63% (19.30%) | 16.73% (17.40%) | 27.77% (28.34%) |
| gallica-18e | 9.51% (10.58%) | 9.07% (10.11%) | 10.92% (11.69%) |
| ocrd-structure | 23.74% (24.75%) | 22.56% (23.51%) | 34.46% (35.74%) |
| all | 17.98% (18.77%) | 16.38% (17.17%) | 24.83% (25.58%) |

ocrz with ft-expanded and the public LM trails Tesseract's better
configuration (the script models, in every collection) by 8.45 points (CI
7.30 to 9.64) and is behind in every collection. Counting only, per
collection, pages read above 50% CER: ocrz 178 of 968, Tesseract (script
models) 61. Whole pages falling apart is part of the loss, so layout is
suspect on this material as well as recognition. The BHL lead does not
carry over to unseen historical print.

Diagnosis must not use these pages. It needs tuning pages of the same
kinds (Fraktur books, early-modern French and Latin print) from other
sources, e.g. further OCR-D and HTR-United repositories.

Confirmation run (ledger line 11), after the paper-grain line-height fix
(9487607), which was chosen on the historical tuning pages:

| Collection | ocrz e717aa2 | ocrz 9487607 |
|---|---|---|
| cremma-fra | 22.64% | 22.53% |
| cremma-lat | 36.38% | 36.02% |
| gallica-16e | 17.80% | 16.94% |
| gallica-17e | 27.77% | 22.29% |
| gallica-18e | 10.92% | 9.40% |
| ocrd-structure | 34.46% | 32.68% |
| all | 24.83% | 22.37% |

-2.46 points (CI -3.27 to -1.72, p 0.0001; tuning pages: -2.51). ocrz now
trails Tesseract's script models by 5.99 points (was 8.45).

Second confirmation run (ledger line 12), after the scanner-border rule
(6e42450): 22.58% against 22.37% (+0.21, CI -0.19 to 0.62, p 0.32). The
rule did not carry over: gallica-16e 16.94% -> 19.55%, cremma-lat 36.02% ->
33.16%, ocrd-structure 32.68% -> 32.04%. This result decided that the rule
be revisited, so that much of the holdout is spent on it. On the tuning
pages the cause was found without the holdout: letters that touch a dark
page edge joined it into one dark component, and the rule erased the text
with the border (a VD page 33.6% -> 85.7%).

Third confirmation run (ledger line 13), a1b96db (tight-line fix; border
rule withdrawn), against 9487607: 22.37% -> 20.98% (-1.39, CI -1.74 to
-1.06, p 0.0001; tuning pages: -1.77). Per collection: cremma-fra 22.38%,
cremma-lat 32.10%, gallica-16e 14.52%, gallica-17e 21.04%, gallica-18e
9.35%, ocrd-structure 31.51%. ocrz now trails Tesseract's script models by
4.60 points (CI 3.72 to 5.53), from 8.45 at the first run.

Rescored with private-use folding (91df855; ledger lines 14-16, read
again since the holdout keeps no readings). Note the names: line 14,
hist-tess-script-mufi, is Tesseract with the collection languages, misnamed;
line 15, hist-tess-script-mufi2, is the script models. Tesseract 17.98%
(collection languages) and 16.38% (script models), ocrz a1b96db 20.98%: the
holdout's OCR-D set is level-2 text with few private-use characters
(ocrd-structure 31.513% -> 31.504%), so the comparison stands at +4.60
points for Tesseract.

Narrow gutters, f6e398a (ledger line 18, hist-ocrz-f6e398a): 20.98% ->
20.75% (-0.23, CI -0.40 to -0.10, p 0.0001; 51 of 968 pages differ);
cremma-fra 22.36%, cremma-lat 31.16%, gallica-16e 14.48%, gallica-17e
20.75%, gallica-18e 9.34%, ocrd-structure 31.18%. The gap to Tesseract's
script models is 4.37 points. Line 17, named --help, is a mistaken
invocation (an option taken for the run name; no reader output, 100% on
the UNLV suite) that carries no information; holdout-score now rejects
run names that do not start with a letter or digit.

Narrow gutters with overhangs and the column test (ledger line 19,
hist-ocrz-ng10, the reader committed after f6e398a): 20.747% -> 20.731%
(-0.016, CI -0.30 to 0.19, p 0.94; 79 pages differ): not confirmed.
ocrd-structure 31.18 -> 30.66, gallica-17e 20.75 -> 20.97, cremma-lat
31.16 -> 31.89, the rest within 0.1. The losses look like the tuning set's
Pradon and branchri pages (narrow gaps beside thin page-edge strips that
f6e398a cut and the column test now refuses). Kept on the tuning evidence
(BHL -0.064, p 0.004; UNLV and NOD flat) and for not splitting tables of
figures; the holdout says the net effect on old print is nil.

Long s (ledger lines 20-21, hist-fa13-tw and hist-fa13-ls, 1.5x fine-tunes
read with 946d947): 20.05% -> 17.92% (-2.14, CI -2.26 to -2.02, p 0.0001;
937 of 968 pages differ); every collection better: cremma-fra 18.93,
cremma-lat 30.90, gallica-16e 11.37, gallica-17e 17.60, gallica-18e 7.03,
ocrd-structure 28.06 (raw 18.74% all). Tesseract's script models: 16.38%.
These are sweep fine-tunes, not the shipped model.

Second look at the narrow-gutter question (ledger line 22, hist-ocrz-ng13,
after the losses of line 19 were traced on tuning pages to edge strips):
20.731% -> 20.529% (-0.202, CI -0.33 to -0.10, p 0.0001; 349 pages differ)
against 23f8a97, and -0.22 against f6e398a. cremma-lat 31.61 and
gallica-17e 20.85 recover part of their losses but stay above f6e398a's
31.16 and 20.75; ocrd-structure 30.13. The holdout has now been looked at
twice for this question, so it is spent for it.
