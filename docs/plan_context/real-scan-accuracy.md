# Real-scan accuracy measurements

Evaluation sets (lines from the CC0 BnL newspaper ground truth, antiqua type):

- `bnl-antiqua-v1` (test): lines whose number is 1 mod 19. Report only; do not
  select recipes or decoding settings on it.
- `bnl-antiqua-val-v1` (validation): lines whose number is 10 mod 19. Use it to
  choose training recipes, prior-correction strength and decoding settings.

Both have 1,015 lines. Build them with `tools/prepare-bnl-eval` (`SPLIT=val` for
the second); score a model with `tools/eval-ocrz`.

## Scoring correction (2026-10-21)

Until commit fb87ccb, `ocrz score` counted the final newline of a hypothesis
file as a character. Both evaluation scripts wrote hypotheses through `paste`,
which ends them with a newline, while references have none. Every CER reported
before then, for ocrz and Tesseract alike, carries about one extra edit per line
(about 2.4 points on these sets). Comparisons between engines were still fair;
absolute numbers were not.

## Run 4 (run4-final, 16,500 steps), corrected scoring

The unframed full recipe (ablation v5) continued on the GPU from step 4,500 to
16,500 with two Fraktur fonts added. The first attempt was killed for running
out of memory near step 9,400 (fixed in cb45f0f) and resumed from its step-9,000
checkpoint. Every setting below was chosen on validation; the test set was
scored once, after those choices.

| Decoding | validation CER | test CER |
|---|---|---|
| best path, no prior | 5.73% | |
| prior alpha 0.5 / 1.0 / 1.5 | 5.30% / 5.24% / 5.32% | |
| best path, prior alpha 1.0 (engine as shipped) | 5.24% | 6.22% |
| + 7-gram LM beam search (width 16, weight 0.22, bonus 0.25) | 3.89% | 4.68% |

The step-9,000 checkpoint scored 6.13% best path and 5.49% with prior alpha 1.0
on validation. Validation LM results were flat (3.89-3.92%) for weight 0.22-0.30
and bonus 0-0.5; weight 0.45 and 0.6 were worse (4.10% and 4.38% at bonus 0.5 or 1).

Against Tesseract 5.5.3 on the same test lines (eng+deu+fra, below): the engine
alone (6.22%) is level with Tesseract's default model (6.29%), and with the
language model (4.68%) it is below Tesseract's best model (4.89%).

## First trained model (run1-final, 3,000 CPU steps), corrected scoring

| Decoding | validation CER | test CER |
|---|---|---|
| best path (as shipped) | 15.08% | 15.56% |
| + label-prior correction, alpha 1.5 | 11.81% | 12.28% |
| + 7-gram LM beam search (width 16, weight 0.45, bonus 1) | 7.13% | 7.81% |

Prior correction (`tools/prior_correct.zig`): adds alpha * log(p_real/p_train)
to each output bias; alpha chosen on validation (flat from 1.5 to 2.0).

Language model (`tools/lm.zig`, experimental, not in the engine): character
7-gram with absolute discounting, trained on the Gutenberg training books with
typographic quotes, decoded by CTC prefix beam search. Settings chosen on
validation; orders 7 and 8 tie, 5 is about 0.5 points worse.

Shipping a language model is an open decision: it would add a per-language data
file to the "small engine" and needs pruning and a compact format first.

### Language-model size versus accuracy (validation, 7-gram)

Pruning drops n-grams seen fewer than N times (`ocrz-lm-eval --min-count N`);
the model stays normalized.

| min count | n-grams | validation CER |
|---|---|---|
| 1 (no pruning) | 7.03 M | 7.13% |
| 2 | 3.63 M | 7.40% |
| 3 | 2.62 M | 7.50% |
| 5 | 1.80 M | 7.78% |
| 10 | 1.10 M | 8.06% |

At a few bytes per n-gram in a compact format, 1-3 M n-grams would be a
several-megabyte data file, comparable to the 4 MB recognizer itself.

## Tesseract 5.5.3 on the test set, corrected scoring

`TESSERACT_LANGS=eng+deu+fra` (the BnL lines are French and German; English
only is markedly worse: best 6.80%, default 8.05%).

| engine | test CER | test WER |
|---|---|---|
| tesseract-best | 4.89% | 16.25% |
| tesseract-default | 6.29% | 19.66% |

## Recipe ablations (2026-10-21)

Each variant fine-tunes run1-final for 1,500 GPU steps of 800 lines (same seed
and schedule) and is scored on validation with best-path decoding. "run2
recipe" is the current data pipeline with ink spread and erosion,
neighbor-line fragments and bilevel thresholding switched off.

| variant | validation CER |
|---|---|
| run1-final (no fine-tuning) | 15.08% |
| run3, CPU, step 5000 | 19.43% |
| v0: run2 recipe | 18.99% |
| v1: run2 recipe without training-time framing | 8.79% |
| v2: run2 recipe without tight crops (framed) | 34.93% |
| v3: run2 recipe with neither framing nor tight crops | 13.12% |
| v5: full current recipe, unframed | 7.69% |
| v6: full current recipe, framed (run later, same seed and fonts) | 16.82% |

Framing training lines was the regression (v0 vs v1), tight crops help (v1
vs v3), and the newer effects (neighbor-line fragments, ink spread and
erosion, bilevel thresholding) add a further point (v1 vs v5). The variant
meant to test the full recipe framed (v4) ran with the unframed default,
which was staged just before it started; it is byte-identical to v5. v6, run
afterwards, tests the full recipe framed: 16.8%, so framing hurts it as much
as it hurt the run-2 recipe. v1 with prior correction
(alpha 1.0) reads validation at 7.77% best path and 5.04% with the 7-gram
language model.

## Speed (rough, machine busy with GPU training at the time)

- ocrz best-path reading: 25 ms per BnL line on one CPU thread (300 lines,
  architecture 1, in-process).
- Tesseract 5.5.3 best, eng+deu+fra: 440 s for the 1,015 test lines, about
  430 ms per line, one process per line (includes start-up and model load).
These are not a fair benchmark yet: both need an idle machine and the same
process model.

## Architecture 2 versus architecture 1 (2026-10-21)

Same seed and recipe (current defaults, Fraktur-enabled fonts), each fine-tuned
from run1-final for 1,500 GPU steps to step 4,500, scored on validation.
Architecture 2 emits one frame per 2 columns instead of 4, with identical
parameter shapes.

| | best path | prior alpha 1.0 | training lines/s |
|---|---|---|---|
| architecture 1 | 7.93% | 7.01% | about 3,000 |
| architecture 2 | 8.08% | 6.86% | about 2,000 |

The difference (0.15 points either way) is within what a reseed would move.
Architecture 2 was meant to keep doubled letters that CTC must separate with a
blank, but doubled-letter counts in the prior-corrected outputs are the same for
both (reference / a1 / a2: ss 168/152/151, tt 69/64/64, ff 49/41/41, ll
155/168/165, nn 85/79/80, mm 72/69/64). The losses on doubles are not a frame-rate
limit. Architecture 1 stays the default: it trains 1.5x faster and reads faster.

## Private-scan valid-word comparison (tools/adjudicate-scans)

Ten scanned book pages from SCS's own library (evaluation only; never trained
on, never committed). Each engine's output is scored by the share of its words
found in a lexicon built from the Gutenberg corpus, with Tesseract `eng` and the
scan's existing text layer as references. All rows use run4-final.

| Layout version | ocrz | Tesseract | text layer |
|---|---|---|---|
| before the line-height fix | 88.6% of 2,303 words | 90.4% of 3,306 | 88.6% of 3,389 |
| line height from strips, components relative to it | 90.0% of 3,308 | 90.4% of 3,306 | 88.6% of 3,389 |

Two pages lost nearly all their text before: a narrow column beside full-height
engravings (9 words read; now 255), and a dense reference sheet (322; now 1,136
at Tesseract's valid-word rate). The page-wide line-height estimate (median
height of ink-row runs) was 177 px on the first page, whose lines are about 30
px: the engravings fill every row and merge the column's lines into one run.
Their hatching, thousands of tiny strokes, also set the median component height
that large-component erasure used as a character size, so text could be erased
as "large". Now line height is the median of row runs within 16 vertical strips,
and components are erased when taller than 4 lines or wider than 18 lines.

### All local scans, and touching lines (2026-10-21)

One page from each of the 145 distinct scanned PDFs with a text layer on the
development machine. "Valid" is the number of words found in the lexicon.

| Layout version | ocrz | Tesseract | text layer |
|---|---|---|---|
| strips (above) | 89.8% of 41,263 (37,054 valid) | 91.5% of 43,083 (39,421) | 91.0% of 42,776 |
| + bands cut at deep row-profile valleys | 87.3% of 44,094 (38,494) | | |
| + a cut needs a line body on both sides | 88.4% of 43,689 (38,621) | | |

The largest loss was a low-resolution page (about 14-px lines) of tightly set
text whose ascenders and descenders touch, so no blank row separates lines:
several lines formed one band, read as garbage or rejected as a picture. Bands
taller than 1.5 lines are now cut where the row ink count falls below 0.3 of
the band's median (text dips between lines; picture texture does not). The
first version also cut large headings at their sparse ascender rows; requiring
dense rows on both sides of a cut removed most of those losses. Against the
version before valley cuts, 30 pages gain more than five valid words and 3 lose
more than five (at most 10).

## Architecture 3 (wider temporal context) versus 1, from scratch (2026-10-21)

Architecture 3 adds a third 256-channel 1x5 temporal convolution (1.34 M
parameters instead of 1.01 M), widening each frame's context from about 40 to
about 56 input columns. Both trained from random initialization with the same
seed, recipe and fonts for 4,500 GPU steps.

| | held-out synthetic | validation best path | validation prior 1.0 | lines/s |
|---|---|---|---|---|
| architecture 1 | 4.72% | 6.89% | 6.32% | about 3,000 |
| architecture 3 | 4.22% | 6.97% | 6.51% | about 2,700 |

More context fits the synthetic lines better but does not read real lines
better, so the real-scan gap is not a context limit. Architecture 1 stays.
Architecture 1 from scratch (6.32% at step 4,500) also beats the run1 lineage at
the same step (v5, 7.69% best path), which carried the earlier framed training.
| + read the negative too when a quarter of the page is dark; keep the more confident of overlapping lines | 88.2% of 44,529 (39,274) | | |

Light text on dark areas: reading the negative of the whole page whenever its
median was dark fixed a white-on-black page but broke pages whose dark photos
surround dark-on-light text (one lost 263 valid words); no page-wide gray
statistic separated the two. Reading both polarities and resolving overlapping
lines by recognizer confidence gains on 12 pages and loses on none, at the cost
of a second pass on dark pages. A single polarity-blind pass (ink as a strong
deviation from the local median, and per-line inversion before recognition) is
the proposed replacement.

## Polarity: training data, not capacity (2026-10-21)

BnL validation lines transformed three ways (tools: a scratch transform of the
PGM files): fully inverted, left half inverted, and one side of a 45-degree
seam through the center inverted. run4-final, which had only seen dark ink on
light paper: 5.2% as scanned, 94.4% inverted (80.2% after framing lines with
their border color, 863c1d1), 52.0% left half, 52.2% diagonal.

Fine-tuning run4-final for 2,000 steps (learning rate about 2.5e-4, seed 41)
with and without polarity transforms in 30% of training lines (half full
inversions, half seams at random angles), all scored with one build:

| | as scanned | inverted | left half | diagonal |
|---|---|---|---|---|
| control (no polarity) | 5.46% | 83.3% | 51.8% | 52.3% |
| polarity 0.3 | 5.67% | 7.3% | 11.9% | 12.8% |

The same 1 M-parameter network reads light-on-dark and mixed lines once its
training data contains them; the cost on ordinary lines after this short run
is 0.2 points. Run 6 trains from scratch with polarity 0.5.

Correction (2026-10-21 09:55): rebuilding fe4125b and rerunning the 145 pages
gives 88.5% of 44,178 (39,097 valid), not the 39,274 recorded above; that
earlier figure came from a build that cannot be reconstructed. Against the
reproduced baseline, framing with the border median (863c1d1) cost 425 valid
words (38,672): layout crops are trimmed to the ink, so strokes fill their
border. The mirrored-percentile paper level that replaces it reproduces the
baseline exactly (39,097) while still giving inverted lines a dark frame.

## Multilingual character language model (2026-10-21)

Same decoder (CTC beam width 16, bonus 0.25), run4-final with prior 1.0, BnL
validation, 7-gram models pruned below count 2:

| Text | n-grams | weight 0.22 | 0.30 | 0.40 | peak RSS of ocrz-lm-eval |
|---|---|---|---|---|---|
| 45 mostly English books | 3.63 M | 3.94% | 3.96% | 4.11% | 0.77 GB |
| + 72 German, French, Dutch, Spanish, Italian, Portuguese books | 8.48 M | 3.75% | 3.76% | 3.78% | 1.27 GB |

Best path without a language model: 5.24%. The multilingual model is 0.19
points better on these German and French lines and less sensitive to the
weight. The RSS figures are the evaluation tool's in-memory counting tables
(GNU time), not the size of a compact model file, which is still to be
designed.

## Apple Vision on the BnL lines (2026-10-21)

`tools/apple_vision.swift` (macOS developer tool) reads line images with
Apple's Vision framework, the recognizer behind Live Text: accurate level,
languages fr-FR, de-DE, en-US. Run on an Apple M4 Max with macOS 26.7.2 over
PNG copies of the same lines, scored with `ocrz score` like every engine.
Correction: the first version of the tool re-sorted Vision's observations by
position with a tolerance, which interleaved lines that Vision returns in
several pieces. Returning Vision's own order fixed it; the correction-on
numbers below are re-measured. Numbers marked * predate the fix and are
upper bounds.

| | validation | test |
|---|---|---|
| Apple Vision, language correction on (default) | 3.36% | 4.19% |
| Apple Vision, language correction off | 4.19%* | 5.29%* |
| Tesseract 5.5.3 best, eng+deu+fra | | 4.89% |
| ocrz run4-final + English 7-gram LM (w 0.22, b 0.25) | 3.94% | 4.68% |
| ocrz run4-final + multilingual 7-gram + word scores | 3.70% | |

About 35 ms per line on the Mac's own hardware; ocrz's 28 ms per line was
one core of the Linux workstation under load, so speeds are not yet comparable. The 21
validation lines with truncated references (pending SCS's audit) penalize
every engine alike.

## Run 6: polarity and real lines, from scratch (2026-10-21)

Same seed (31), steps (16,500), architecture 1 and recipe as run 5; 6a adds
polarity 0.5 (half the training lines inverted or seam-split); 6b adds, on
top of 6a, real BnL antiqua training lines at real_fraction 0.1 (17,188 lines,
none from the validation or test residues). Best path, no prior correction, no
language model, one build (034e83c):

| | as scanned | inverted | left half | diagonal |
|---|---|---|---|---|
| run 5 | 5.57% | 83.2% | 51.3% | 51.4% |
| run 6a | 5.96% | 6.06% | 9.47% | 9.11% |
| run 6b | 2.15% | 2.16% | 2.74% | 2.65% |

Polarity from scratch costs 0.4 points on ordinary lines and removes the
polarity failure. Caution on 6b: the BnL release is shuffled with no page
ids, so 6b trained on other lines of the same newspaper pages as these
validation lines, and part of its gain can be familiarity with those pages
rather than general reading. Out-of-source checks: the Bell Curve page against
its ABBYY layer reads 4.82% (run4-final), 4.78% (6a), 5.02% (6b).

## NOD Old Books: an out-of-source page test (2026-10-21)

322 English book pages with paragraph-level ground truth (evaluation only;
see docs/training_sources.md). Whole pages are read, normalized with
`tools/normalize-page-text` (line-end hyphens before a lowercase letter are
joined, line breaks become spaces) and scored with `tools/score-pages`; a
missing reading counts as an empty page.

| Engine | CER | WER |
|---|---|---|
| Tesseract 5.5.3 best, eng | 1.52% | 5.02% |
| Apple Vision (correction on) | 1.96%* | 5.70%* |
| ocrz run6b, best path, no LM | 3.22% | 8.14% |
| ocrz run6a, best path | 3.88% | |
| ocrz run4-final, best path | 4.83% | |

\* The Apple run lost its line breaks before scoring, so its hyphenated line
ends count as errors; to be re-run. ocrz has no language model in
`read-page` yet, while Tesseract and Apple use their dictionaries, so this is
not yet a like-for-like comparison. ocrz reads a woven-cane photograph on one
page as text (layout picture rejection).

## Which errors? Edit regions on BnL and NOD (2026-10-21)

Each reading is aligned to its reference (Levenshtein); a run of adjacent
edits is one region, e.g. reference "m" read as "rn". Best path, no LM.

Touching-letter confusions (rn/m, cl/d, li/h, ri/n, vv/w, in/m) are rare:
on BnL validation 51 of 1,351 regions for run4-final (n/u alone 29) and 20 of
412 for run6b; on NOD, 310 of 6,227 for run6b, of which 220 are the digit 1
read as I (old-style figures). Genuine multi-letter merges such as h read as
"li" number a handful. Tesseract makes the same kinds of confusion (132
regions on NOD, mostly I read as 1).

NOD regions by kind, quotes folded (curly to straight; the key mixes both
styles across pages, so folding is fair to every engine, CER run6b 3.22% to
3.12%, Tesseract 1.52% to 1.43%):

| Kind | ocrz run6b | Tesseract |
|---|---|---|
| letter substitution | 2,441 | 1,023 |
| deleted text | 730 | 115 |
| case only (likely small capitals) | 707 | 299 |
| inserted text | 637 | 160 |
| spaces only | 522 | 560 |
| punctuation only | 474 | 866 |
| digit against I/l/i | 368 | 241 |

ocrz's excess is letter substitutions (where a word layer helps), deleted
and inserted text (layout: missed lines and pictures read as text) and case.
Targeted training for touching letters would address a small share.

## Handoff experiment, lattice arm (2026-10-21)

The lattice (`tools/lattice.zig`, `ocrz-lm-eval --lattice-beams`) keeps, for
each frame, every class (blank included) within `beam` nats of the frame's
best, and merges consecutive frames that keep the same single class. A path
picks one entry per slot and collapses the CTC way, so readings of different
lengths share frames. Encoding: LEB128 slot count, entry counts, classes and
scores in 1/16-nat steps; the decoder always reads the decoded bytes. Same
model, LM, settings and lines as the top-k arm. Timing: one thread per line on
a loaded machine (full-logit beam 2.92 ms per line there).

| beam (nats) | oracle CER | lines reachable | CER | bytes mean | p95 | build ms | decode ms |
|---|---|---|---|---|---|---|---|
| 0 (1-best) | 5.32% | 372 | 5.24% | 235 | 306 | 0.42 | 0.78 |
| 1 | 4.15% | 475 | 4.60% | 257 | 335 | 0.42 | 0.88 |
| 2 | 3.30% | 576 | 4.16% | 279 | 365 | 0.42 | 0.98 |
| 3 | 2.75% | 672 | 3.97% | 304 | 401 | 0.42 | 1.12 |
| 4 | 2.31% | 739 | 3.83% | 333 | 447 | 0.42 | 1.26 |
| 5 | 1.98% | 793 | 3.73% | 370 | 511 | 0.42 | 1.48 |
| 6 | 1.72% | 841 | 3.72% | 416 | 595 | 0.42 | 1.73 |
| 8 | 1.28% | 906 | 3.70% | 560 | 912 | 0.42 | 2.59 |

The lattice oracle does not apply the scorer's trailing-space trim, which
overstates it by about 0.08 points (the 1-best row). Test set, beam 5 only:
4.53% (full logits 4.52%, oracle 2.50%, 376 bytes mean).

## Handoff decision

Both formats reach the full decoder's 3.70-3.73% on validation: a tie. The
test-set difference (lattice 4.53%, top-k 4.66%) comes from one run with no
significance test, and using the test set to choose would wear it out as a
final check, so it does not decide this. The lattice is chosen on structure.
It is the more general container: a top-k handoff can be written as a lattice
(each position a slot of its candidates, plus the deletion and gap options),
but top-k cannot put a letter between two adjacent ones. The word layer
therefore reads lattices, and a top-k-style pruning rule remains possible
inside one if data later favors it. It also keeps the recognizer's evidence
unreshaped (INTENT.md, keep evidence). Top-k is half the size (172 against 370
bytes per line), which is small next to the 10.8 MB language model, and most
lattice bytes are certain blank slots that can be dropped (untested). The
top-k code stays on its experiment branch for reruns, including the pending
paired significance test on validation.

From here on, BnL test is used once per finished milestone, not for design
choices; close calls go to validation with a paired significance test.

Both arms found that the word layer, not the format, now limits accuracy:
at the level where CER stops improving, the best reading the handoff contains
scores about 2% CER (the oracle), while the word layer picks readings scoring
3.73%, and about 20% of lines contain no exact path to the reference. Better
word-layer search and scoring could recover up to about 1.7 points on these
lines.
## Word-layer error analysis (2026-10-21)

Where do the 1.75 points between the pick (3.73%) and the lattice oracle
(1.97%, scorer-trimmed) go? Same setup as the lattice arm at beam 5.
`ocrz-lm-eval --diagnose-widths W,... --diagnose-out FILE` writes one row per
configuration and line: the beam's pick and the oracle reading, each scored
under the decoder's own objective by `lm.pathTerms` (CTC forward sum over the
lattice, LM log probability, length, known and unknown word letters). The
oracle reading is `lattice.oraclePath`: a fewest-edit reading, ties broken
toward the most probable single path; on reachable lines it equals the
reference. Tests: with no pruning, the beam's pick matches a brute-force
argmax over all readings and its terms match pathTerms within 1e-9.

A gap line (oracle fewer edits than the pick) is a search error when the
oracle reading scores higher than the pick, and a scoring error otherwise.

| width 16 | lines | gap edits | points |
|---|---|---|---|
| reachable, search error | 0 | 0 | 0 |
| reachable, scoring error | 178 | 307 | 0.74 |
| unreachable, search error | 0 | 0 | 0 |
| unreachable, scoring error | 129 | 424 | 1.02 |

No search errors. Wider beams barely move: CER 3.729% (16), 3.729% (32),
3.727% (64), 3.720% (128); width 128 changes 18 picks, all to readings with a
higher objective, 6 with fewer edits and 5 with more.

Scoring errors (307 lines), unweighted preference of recognizer and LM:
both prefer the pick 143 lines (438 edits); recognizer prefers the pick, LM
the oracle 104 (203); recognizer the oracle, LM the pick 59 (89). The
objective margin is large: median 3.9 nats, p25 1.7. Of the reachable gap
lines, 28 are the reference plus extra characters at the line's end (62
edits, for example "la ville. T").

Unreachable lines (222): the nearest reading still needs 822 edits. 25
lines begin or end with an unmatched run of 3 or more characters (410 of the
822), nearly all references that transcribe only part of the printed line
(the reference-audit item); there the oracle earns part of its lead by
dropping letters from untranscribed text ("repentnt" against the pick's
"repentant"), so about 64 gap edits there are not real. The other 397
edits are mostly letter substitutions on Fraktur lines (d->b 21, h->d,
s->f), "-" in the reference where the print has an em dash (32), and „ read
as a comma (16).

Re-weighting, 320 configurations (LM 0.15-0.5, bonus 0-0.75, word 0-0.6,
unknown 0-0.4), tuned on one half of the lines by name and scored on the
other: tune on the first half, the held-out half goes from 3.912% to 3.874%;
tune on the second half, the other goes from 3.547% to 3.537%. In-sample
best over all lines: 3.669% (LM 0.30, bonus 0, word 0.4, unknown 0).
Re-weighting does not recover the gap.

## Handoff experiment, top-k arm (2026-10-21)

Question: what does the word layer lose when it reads a compact handoff from
the glyph recognizer instead of the full per-frame logits? This arm hands over
top-k characters per position (`tools/topk.zig`, `ocrz-lm-eval --topk-ks
--topk-thresholds`). Positions are the runs of the per-frame argmax: each run
of one character is a letter position, each run of blank frames a gap
position. A candidate's score is a Viterbi-style approximation of the best CTC
path emitting exactly that candidate in the segment (each frame takes the
better of blank and the candidate; if the candidate never beats blank, its best
frame pays the difference), relative to the position's best. Class 0 means "no
character", so letter positions can be deleted and gap positions (kept only
when a character survives the cut) can restore a dropped character. k = 1 is
exactly the best path (tested). Encoding: varint position count, one bitmap
bit per position (has alternatives), a count byte for those, one byte per
class (255 escapes) and one byte per non-first score (1/8-nat steps). The
decoder is a beam search over positions x candidates with the same scores as
the frame beam (width 16, LM weight 0.22, bonus 0.25, word +0.2/-0.1 per
letter, min length 3); readings reached by several choices merge by log-sum.
The oracle is the fewest edits of any choice of candidates, after the same
trailing-space trim the scorer applies (tested against exhaustive search).

run4-final, prior 1.0, multilingual 7-gram (min count 2), BnL validation
(1,015 lines, 105.3 frames per line; the f32 logits are 142 kB per line).
Times are thread CPU per line with 32 threads running; the frame beam takes
6.0-6.3 ms per line, the best path 0.04 ms.

| k | threshold | oracle CER | lines reachable | CER | bytes mean | p95 | build ms | decode ms |
|---|---|---|---|---|---|---|---|---|
| 1 | any | 5.24% | 383 | 5.24% | 49.0 | 65 | 0.7 | 0.05 |
| 2 | 1e-1 | 3.62% | 550 | 4.37% | 75.8 | 108 | 0.8 | 0.25 |
| 2 | 1e-2 | 3.11% | 632 | 4.19% | 103.9 | 156 | 0.8 | 0.40 |
| 2 | 1e-3 | 2.89% | 665 | 4.15% | 139.7 | 209 | 0.9 | 0.60 |
| 3 | 1e-2 | 2.60% | 699 | 3.97% | 111.2 | 172 | 0.8 | 0.44 |
| 3 | 1e-3 | 2.29% | 760 | 3.92% | 157.2 | 244 | 0.9 | 0.68 |
| 5 | 1e-2 | 2.33% | 743 | 3.79% | 117.2 | 188 | 0.8 | 0.46 |
| 5 | 1e-3 | 1.93% | 815 | 3.73% | 172.0 | 286 | 0.9 | 0.76 |
| 5 | 1e-4 | 1.71% | 846 | 3.73% | 255.2 | 418 | 0.8 | 1.07 |
| 8 | 1e-2 | 2.23% | 754 | 3.78% | 121.5 | 200 | 0.7 | 0.45 |
| 8 | 1e-3 | 1.77% | 834 | 3.73% | 182.8 | 318 | 0.7 | 0.72 |
| 255 | none | 0.01% | 1012 | 3.71% | 43,456 | 56,628 | 2.2 | 161 |

Full-logit frame beam on the same lines: 3.70%. The last row keeps every class
at every position: almost any reading is then expressible (a gap next to a
letter position can split "m" into "rn"), so the format's structure costs
almost nothing and the losses come from pruning. Test set, chosen level k = 5,
threshold 1e-3 only: 4.66% (oracle 2.66%, 173.3 bytes mean, p95 294) against
the frame beam's 4.52% and best path 6.22%.

## Compact LM file (2026-10-21)

`src/lm_file.zig` (formerly tools/lm_file.zig) stores the character n-gram model and the lexicon in one
file that the decoder queries in place (one read, a memory map or a WASM
fetch; no rebuild at load). The n-gram model is a bit-packed reversed-context
trie: level k holds the contexts of length k sorted by (parent, prepended
class), each with a contiguous child range one level down and a class-sorted
range of next-class events. Exact files store counts and totals and give
`lm.NGram.probability` bit for bit; quantized files store each event's share
(c - D)/T and each context's weight D·distinct/T as q-bit codes into
per-level codebooks (1-D Lloyd in log space). The lexicon is a quotient
filter over the in-memory word hashes (16 remainder bits by default). Load
checks a checksum and every structural invariant (O(size), no allocation), so
any file that loads is safe to query.

Built with `ocrz-lm-eval --lm-out F --order N --min-count M --value-bits Q
--lexicon-bits L`, used with `--lm-file F`. Same model and decoder settings
as the reference (run4 prior 1.0, lattice beam 5, width 16, LM weight 0.22,
bonus 0.25, word +0.2/-0.1 per letter, min length 3). At 7-gram min-count 2
exact, `--lm-verify true` found 14,032,343 of 14,032,343 queries bit-equal and
the lexicon identical on all 7,375 reference words; CER 3.73% (lattice) and
3.70% (full logits), as in memory.

Sizes are measured; zstd -19 and gzip -9 stand in for a compressed WASM
download. Load = read + validate (one thread); RSS is the load-only process.
Validation has about 41.6k reference characters, so 0.01 points is about 4
edits; see "Paired significance test" below for which differences are real.

| order | min count | value bits | bytes | zstd | val CER | test CER | read + validate ms | RSS |
|---|---|---|---|---|---|---|---|---|
| in memory | 2 | | (1.27 GB RSS) | | 3.73% | 4.53% | ~60 s training | |
| 7 | 2 | exact | 51.8 MB | 27.7 MB | 3.73% | 4.53% | 38 + 53 | 52 MB |
| 7 | 2 | 8 | 38.4 MB | 27.3 MB | 3.74% | | 25 + 49 | 39 MB |
| 7 | 2 | 4 | 32.5 MB | 23.3 MB | 3.74% | | 23 + 52 | 34 MB |
| 7 | 3 | 4 | 23.8 MB | 17.1 MB | 3.75% | | 20 + 42 | 25 MB |
| 7 | 5 | 4 | 16.8 MB | 12.2 MB | 3.74% | | 11 + 26 | 18 MB |
| 7 | 10 | exact | 17.0 MB | 10.7 MB | 3.71% | | 11 + 19 | 17 MB |
| 7 | 10 | 4 | 10.8 MB | 8.0 MB | 3.70% | 4.55% | 7 + 17 | 12 MB |
| 7 | 10 | 2 | 9.9 MB | 7.0 MB | 3.71% | 4.56% | 7 + 17 | 11 MB |
| 7 | 10 | 1 | 9.5 MB | 6.6 MB | 3.76% | | 7 + 16 | 11 MB |
| 7 | 20 | 4 | 7.0 MB | 5.3 MB | 3.76% | 4.62% | 5 + 11 | 8 MB |
| 7 | 50 | 4 | 3.9 MB | 3.0 MB | 3.89% | | 3 + 6 | 5 MB |
| 7 | 100 | 4 | 2.6 MB | 2.1 MB | 3.99% | | 2 + 4 | 4 MB |
| 7 | 200 | 4 | 1.8 MB | 1.5 MB | 4.11% | | 1 + 2 | 3 MB |
| 6 | 2 | 4 | 13.0 MB | 9.3 MB | 3.80% | | 9 + 19 | 14 MB |
| 6 | 5 | 4 | 7.8 MB | 5.8 MB | 3.80% | | 5 + 11 | 9 MB |
| 6 | 10 | 4 | 5.6 MB | 4.2 MB | 3.74% | 4.65% | 4 + 8 | 7 MB |
| 6 | 20 | 4 | 4.0 MB | 3.1 MB | 3.81% | | 3 + 6 | 5 MB |
| 6 | 50 | 4 | 2.6 MB | 2.1 MB | 3.90% | | 2 + 4 | 4 MB |
| 5 | 2 | 4 | 4.5 MB | 3.4 MB | 3.88% | | 3 + 6 | 6 MB |
| 5 | 10 | 4 | 2.5 MB | 2.0 MB | 3.84% | 4.73% | 2 + 3 | 4 MB |
| 5 | 20 | 4 | 2.1 MB | 1.7 MB | 3.85% | | 2 + 2 | 4 MB |
| 5 | 50 | 4 | 1.6 MB | 1.4 MB | 3.96% | | 1 + 2 | 3 MB |

8-bit and 4-bit values give the same CER within 0.01 points at 7-gram min
count 2, 3, 5, 10 and 20. Lexicon remainder bits 64 / 16 / 12 / 8 at
7-gram min 2, 8-bit: 2.41 / 0.84 / 0.65 / 0.45 MB of lexicon, CER 3.73 /
3.74 / 3.74 / 3.72%. Decode, one thread, lattice beam 5, loaded machine:
in memory 1.46 ms per line, exact file 1.64, 7/10/4 1.58, 6/10/4 1.55,
5/10/4 1.56 ms.

Pruning to count 10 costs nothing here (both sets), and quantization to 4 or
even 2 bits costs nothing; below about 5 MB order and pruning start to cost.
Where the bytes go at 7/10/4: classes 4.16 MB (9 bits each), offsets
4.00 MB, values 1.85 MB, lexicon and tables 0.84 MB. Block-relative offsets
and a remap to the classes actually seen would cut the first two (untested).

Recommended: 7-gram, min count 10, 4-bit (10.8 MB, 8.0 MB zstd) as the
default; 5-gram, min count 10, 4-bit (2.5 MB, 2.0 MB zstd) as the small
option, 0.2 points worse on test and still below Tesseract-best's 4.89%.
6-gram min 10 (5.6 MB, 4.2 MB zstd) sits between them.

## Paired significance test (2026-10-21)

`ocrz-paired A.tsv B.tsv` (tools/paired.zig, CLI tools/paired_cli.zig)
compares two systems scored on the same lines. Each input is
`ocrz-lm-eval --lines-out FILE` output: a header `line ref_chars edits`, then
one tab-separated row per line, sorted by line id. The files are paired by
line id; different line sets or reference lengths are an error. The tool
reports each corpus CER (sum of edits over sum of reference characters), the
difference B - A, a 95% interval from a paired bootstrap over lines (10,000
resamples of the lines with replacement; both corpus CERs recomputed from the
resample's pooled edits and characters; percentile interval), and a
two-sided p-value from a paired sign-flip test.

The p-value comes from the permutation test rather than from the bootstrap
because the bootstrap distribution is centered on the observed difference,
not on the null. Under "no difference" each line's d = edits_B - edits_A is
equally likely to have either sign, so the test flips signs at random and
counts sums at least as far from zero as the observed one, reported as
(1 + hits) / (1 + resamples); its floor at 10,000 resamples is 1e-4. The
pooled reference length is the same under every flip, so this tests the
corpus CER difference itself. The PRNG is seeded (`--seed`, default 1);
`--json` gives machine output. Tests: identical systems give 0, [0, 0] and
p = 1; a constant per-line shift is recovered exactly; seeded output repeats;
the sign-flip p matches exhaustive enumeration of all 2^8 assignments, and
the bootstrap CDF matches exhaustive enumeration of all 4^4 resamples.

`--lines-out` needs exactly one decoding configuration (one weight, bonus,
word bonus, unknown penalty and minimum length) and at most one lattice beam:

    ocrz-lm-eval --corpus corpus/cache/gutenberg --model corpus/cache/models/run4-prior1.0.ocrz \
      --eval corpus/cache/eval/bnl-antiqua-val-v1 --order 7 --min-count 2 --width 16 \
      --weights 0.22 --bonuses 0.25 --word-bonuses 0.2 --unknown-penalties 0.1 \
      --min-word-lengths 3 --lattice-beams 5 --lines-out lattice5.tsv
    ocrz-paired lattice5.tsv other.tsv

Results on BnL validation (1,015 lines, 41,642 reference characters). A is
the reference decoder throughout: run4 prior 1.0, multilingual 7-gram min
count 2 in memory, lattice beam 5, width 16, LM weight 0.22, bonus 0.25, word
+0.2/-0.1 per letter, minimum length 3 (3.729%). Each row changes one thing.
ΔCER is B - A in percentage points; "differ" counts lines whose edit counts
differ.

| B (change from A) | B CER | ΔCER | 95% CI | p | differ |
|---|---|---|---|---|---|
| top-k handoff, k 5, threshold 1e-3 | 3.734% | +0.005 | -0.060 to +0.068 | 0.94 | 94 |
| full logits instead of the lattice | 3.703% | -0.026 | -0.066 to +0.012 | 0.22 | 38 |
| English-only LM (45 books, 3.63 M n-grams) | 3.910% | +0.180 | +0.101 to +0.261 | < 1e-4 (floor) | 141 |
| no word scores (word 0, unknown 0) | 3.763% | +0.034 | -0.007 to +0.075 | 0.14 | 44 |
| compact LM file, 7-gram min 10 4-bit (replaces LM and lexicon) | 3.698% | -0.031 | -0.102 to +0.038 | 0.43 | 116 |

Per-line sums reproduce each run's printed CER. The top-k run used the
experiment branch's code with a per-line print added in a scratch copy, not
merged. A second seed (2) moves the top-k interval ends by under 0.002
points. The English-only CER here (3.91%) is with the lattice and word
scores; the 3.94% in the multilingual section is the frame beam without them.

What holds up: the multilingual LM's gain over English-only (0.18 points) is
real. Lattice and top-k are tied, as recorded; the interval rules out a
difference larger than about 0.07 points either way. The lattice's cost
against full logits, the word scores' gain and the compact file's apparent
gain are all within noise; the compact file is no worse than in memory
beyond +0.04 points. Caveat: lines from one page may have correlated
errors, which would make these intervals too narrow; a bootstrap over pages
needs page ids, and the validation line ids (00000, 00001, ...) carry none.

## Fonts: expanded selection, matched fine-tunes (2026-10-21)

Two 2,000-step fine-tunes of run6b (steps 16,500 to 18,500, same seed 31,
batch 800, schedule, polarity 0.5, real_fraction 0.1 BnL antiqua lines and
the 45 books run6b saw), differing only in fonts: ft-current uses
`training-fonts` (1,109 train faces), ft-expanded adds the font inventory
selection (docs/training_sources.md; 6,184 distinct training faces, 10,042
draw slots: new text and blackletter faces twice, monospace, display and
handwriting once, the `training-fonts` faces once). Best path, no LM, one
build (2a9af0e); NOD and validation read the same way as run6b, whose
numbers this procedure reproduces exactly (2.15%, 3.22%/3.12%).

| | BnL validation | NOD strict | NOD quotes folded |
|---|---|---|---|
| run6b | 2.149% | 3.223% | 3.123% |
| ft-current | 2.185% | 3.183% | 3.083% |
| ft-expanded | 2.154% | 2.945% | 2.849% |

ocrz-paired (10,000 resamples, seed 1), ft-expanded minus ft-current:
validation lines -0.03 points (95% CI -0.11 to +0.05, p = 0.47, within
noise); NOD pages (page-level bootstrap, 322 pages) -0.24 points strict
(CI -0.40 to -0.11, p < 1e-4) and -0.23 folded (CI -0.40 to -0.11,
p < 1e-4). The fine-tune alone (ft-current minus run6b) is within noise on
both (validation +0.04, p = 0.29; NOD folded -0.04, p = 0.55), so the NOD
gain comes from the fonts. One seed and one pair of runs: the variance
between training runs is not measured, and the weights were not tuned.

## Word layer in the shipped reader (2026-10-21)

The lattice, the beam search and the LM file reader moved into the core
(src/lattice.zig, src/beam.zig, src/lm_file.zig). `ocrz read-line` and
`read-page` take `--lm FILE`; the C ABI has `ocrz_lm_load` and
`ocrz_read_line_with` / `ocrz_read_page_with` with an options struct whose
defaults are the settings above (lattice beam 5, width 16, LM weight 0.22,
bonus 0.25, word +0.2/-0.1 per letter, min length 3). The reader rounds
lattice scores to the handoff encoding's 1/16-nat steps, so it decodes
exactly what `ocrz-lm-eval --lattice-beams 5 --lm-file` decodes (tested on
random logits). Without `--lm` the output is unchanged.

End to end through the CLI (ReleaseFast, one process per line or page),
default LM file 7-gram min count 10 4-bit (10.8 MB):

| set | model | no LM | with LM | Δ (95% CI), p | units differ, worse / better |
|---|---|---|---|---|---|
| BnL validation, 1,015 lines | run4 prior 1.0 | 5.238% | 3.698% | -1.539 (-1.705 to -1.372), 1e-4 (floor) | 484 lines, 54 / 430 |
| NOD Old Books, 322 pages, strict | run6b | 3.22% (WER 8.14%) | 2.68% (WER 6.09%) | -0.543 (-0.689 to -0.439), 1e-4 (floor) | 301 pages, 30 / 271 |
| NOD, quotes folded | run6b | 3.12% (WER 7.79%) | 2.58% (WER 5.69%) | -0.539 (-0.683 to -0.433), 1e-4 (floor) | 302 pages |

The BnL run reproduces the compact-file row above (3.698%) and the best path
(5.24%); the NOD no-LM run reproduces the stored run6b readings exactly. The
NOD paired test resamples pages, so page-level correlation is accounted for
there. Tesseract-best's 1.52% on NOD is still ahead.

Cost, CPU time (user + sys) on a loaded machine (load average about 25):
a BnL line costs 43 ms without the LM and 83 ms with it per process, of
which startup is 20 ms and 55 ms (startup on a 1 x 1 image; the difference
is reading, copying and validating the 10.8 MB file). Reading itself is
then about 23 ms and 28 ms per line, so the word layer adds about 4-5 ms per
line here (inferred by subtraction; earlier in-process decode timing was
1.6 ms per line). A NOD page costs 1.12 s without and 1.19 s with the LM.
A long-running reader would load the LM once; the CLI loads it per call.

## Run 7: expanded fonts and the multilingual corpus, from scratch (2026-10-21)

Run 6b's recipe (architecture 1, seed 31, 16,500 steps, batch 800, warmup
200, peak learning rate 0.001 with cosine decay, polarity 0.5, real_fraction
0.1 BnL antiqua training lines) with two changes: the expanded font
selection at ft-expanded's weights, and all 117 Gutenberg books (45 English
plus the 72 multilingual ones). Built from yolo at 6d870c6
(`zig build tools -Dgpu=true -Doptimize=ReleaseFast --prefix zig-out/gpu`),
run from the repository root, one GPU job at idle priority:

```bash
TF=$(nix build .#training-fonts --print-out-paths)
build-budget --project ocrz -- chrt --idle 0 nice -n 19 zig-out/gpu/bin/ocrz-train \
	--fonts "$TF" --font-list corpus/cache/models/fonts/selection-v1.tsv \
	--font-weight dir=2 --font-weight text=2 --font-weight blackletter=2 \
	--font-weight monospace=1 --font-weight display=1 --font-weight handwriting=1 \
	--corpus corpus/cache/gutenberg --out corpus/cache/models/run7.ocrz \
	--architecture 1 --threads 24 --batch 800 --steps 16500 --warmup 200 --lr 0.001 \
	--eval-every 1500 --eval-size 400 --seed 31 --device gpu \
	--set polarity=0.5 --set real_fraction=0.1 --real corpus/cache/real/bnl-antiqua-train \
	> corpus/cache/models/run7.log 2>&1
```

`corpus/cache/models/fonts/selection-v1.tsv` is the 7,029-face selection
(tools/select-fonts plus tools/instance-fonts over the inventory manifest);
`--font-weight dir=2` has no effect (weights apply to list fonts only) and is
kept so the flags match ft-expanded. The fonts the run sampled from are in
`corpus/cache/models/run7.ocrz.fonts.tsv`.

Results (final model, step 16,500; best path, no LM; same reading and
scoring as run6b and ft-expanded above). The run took about 80 minutes at
about 2,700 lines/s; synthetic held-out CER 5.89% (not comparable with
run6b's 4.30%, the held-out fonts differ).

| | BnL validation | NOD strict | NOD quotes folded |
|---|---|---|---|
| run6b | 2.149% | 3.223% | 3.123% |
| ft-expanded (run6b + 2,000 steps, expanded fonts) | 2.154% | 2.945% | 2.849% |
| run7 | 2.003% | 3.076% | 2.980% |

ocrz-paired (10,000 resamples, seed 1; NOD bootstrapped over its 322 pages):

| B - A | BnL validation | NOD strict | NOD folded |
|---|---|---|---|
| run7 - run6b | -0.146 (CI -0.248 to -0.048, p = 0.004) | -0.147 (CI -0.387 to +0.017, p = 0.13) | -0.144 (CI -0.384 to +0.020, p = 0.15) |
| run7 - ft-expanded | -0.151 (CI -0.252 to -0.053, p = 0.003) | +0.131 (CI +0.066 to +0.202, p < 1e-3) | +0.131 (CI +0.066 to +0.203, p < 1e-3) |

Run 7 is better than run6b on BnL validation; on NOD it is 0.15 points
better but the interval includes zero. It is worse than ft-expanded on NOD.
Run 7 changes fonts and books at once, so the split between them is not
measured; the multilingual books (French and German, like the BnL
newspapers) may explain the BnL gain and do nothing for English NOD.
ft-expanded also trained 2,000 more steps at the low end of the schedule.
One seed per run.

## Language-model weight is text-dependent (2026-10-21)

With the language model in the reader (default file, lattice beam 5, width
16, word scores +0.2/-0.1, min length 3), BnL validation lines and NOD pages,
for run6b, the expanded-font fine-tune (ft-expanded) and run 7:

| with LM, defaults (weight 0.22, bonus 0.25) | BnL validation | NOD strict | NOD folded |
|---|---|---|---|
| run6b | 2.02% | 2.68% | 2.58% |
| ft-expanded | 2.18% | 2.52% | 2.44% |
| run7 | 2.03% | 2.57% | 2.48% |

Paired (ocrz-paired; NOD resampled by page): ft-expanded is 0.16 worse than
run6b on BnL (CI 0.07 to 0.25) and 0.16 better on NOD (CI 0.04 to 0.32);
run 7 ties run6b on BnL (+0.01, p = 0.86) and is 0.11 better on NOD
(p = 0.085, not significant); run 7 is 0.15 better than ft-expanded on BnL
and ties it on NOD (+0.05, p = 0.22).

A grid over LM weight (0 to 0.22) and bonus (0, 0.1, 0.25) on BnL
validation puts every model's optimum at weight 0.05-0.08, bonus 0.25:
run 7 1.75%, run6b 1.83%, ft-expanded 1.89%. Checked on NOD (not used for
tuning), that setting is significantly worse for all three: run6b +0.20
(CI 0.13 to 0.29), ft-expanded +0.07 (0.03 to 0.12), run 7 +0.18
(0.13 to 0.23). The best weight depends on the text: the language model
knows English books well and helps more there, while BnL's French, German
and Luxembourgish newspaper lines, full of names, are where it misleads. The
default stays at 0.22. Next: a weight that varies per line with how well the
LM knows the text (its per-character log probability of the best path, or
the detected language). `ocrz read-line/read-page` now take `--lm-weight` and
`--lm-bonus` for such experiments.

## NOD overlap with the language model's books, and speed (2026-10-21)

The language model and lexicon were built from 117 Gutenberg books, so a NOD
book among them would flatter every NOD result read with `--lm`. Every word
8-gram (lowercased, letters only) of the 322 NOD reference pages was looked
up in all 117 books (training and held-out halves alike). A positive control,
31 lines copied from one of the books, matched 338 of its 338 8-grams.

No NOD book is in the corpus. 12 pages share any 8-gram with any book; 6
share four or more, all with the King James Bible (pg10), through quoted
scripture: a073 42 of its 357 8-grams, a052 19, a059 17, e036 16, a021 4,
e037 4. The other 6 share one each.

On those 6 pages run 7 reads 1.85% CER by best path and 1.46% with the LM
(-21% of errors), against -17% over all of NOD (3.08% to 2.57%). The LM saves
48 edits there; if all of them were memorization, NOD's 489,761 reference
characters would be flattered by at most 0.01 points. The NOD results stand.

Speed, same 30 NOD pages (every 11th), one after another, one thread each
(Tesseract with OMP_THREAD_LIMIT=1), load average about 5 on 32 threads,
one process per page including start-up and model loading:

| Engine | wall s | CPU s (user + sys) | s per page |
|---|---|---|---|
| Tesseract 5.5.3 best, eng, default page segmentation | 62.8 | 62.2 | 2.09 |
| ocrz run 7 + LM | 55.5 | 55.0 | 1.85 |
| ocrz run 7, best path | 51.3 | 50.8 | 1.71 |

ocrz is about 13% faster than Tesseract-best on whole pages, not the
multiple that line-level timings suggested. Neither engine used more than one
core here. Tesseract's fast models and ocrz's per-page profile are not yet
measured.

## Evaluation-overlap gate and EPUB text (private track, 2026-10-21)

Every private text passes `ocrz-overlap` (tools/overlap.zig, pure; its I/O
adapter tools/overlap_cli.zig) before use. It indexes every word 8-gram of
the evaluation references (the 322 NOD pages and the 2,030 BnL test and
validation lines), with words as maximal runs of Latin, Greek or Cyrillic
letters, lowercased, and anything else a separator. N-grams run across line
breaks; any line a shared 8-gram touches is dropped from the filtered copy.
N-grams are 64-bit hashes, so a false match is possible but improbable (near
1e-4 for a billion candidate n-grams). The unit tests include a positive
control (every 8-word window of a reference is caught, no 7-word window is)
and a specificity case; on real data it reproduces the awk prototype above
exactly (a073 shares 42 of its 357 8-grams with pg10; a052 19, a059 17, e036
16, a021 4, e037 4). Its blind spot: 1,015 of the 2,030 BnL lines are shorter
than 8 words and index nothing, so the gate covers the longer half of BnL.

SCS's private collection holds 975 EPUB files (another 776 `._` AppleDouble
stubs were ignored). `tools/epub-text` (LuaJIT, unzip) writes each book's
spine documents in order, one paragraph per line, entities and invisible
characters handled, and skips non-linear items, the navigation document,
guide or landmark cover, contents, title, copyright and index pages, and
files named as such (whole words of the file name only: calibre names whole
books index_split_NNN, and some generators number every item nav_N). Run at
nice 19 with idle I/O, 4 books at a time, reading each EPUB in place: 296 s
for extraction, deduplication and the gate. 969 books gave text (6 are
image-only picture books or comics; none was DRM-encrypted); 717 distinct
texts, 709 after merging equal title and author (longest kept); 546 million
characters, median 556 thousand per book. Declared languages: 691 English,
2 Chinese, 2 Italian, 1 each French, German, Russian and Arabic, 10
undeclared. The gate found 18 books sharing any 8-gram, all with NOD and
none with BnL: one book shares 10 with one NOD page (a quotation), one shares
2, and 16 share one each. 23 lines (41 KB) were removed in all. The texts,
their manifest and the build script stay in the untracked corpus/private and
docs/private.

## Private-track language model, first slice (2026-10-21)

A private-track LM (INTENT.md; never shipped) built from the 117 Gutenberg
books plus 120 million characters of English text from SCS's private book
collection (87 books, after the evaluation-overlap gate), about 3.5 times the
public corpus. Same recipe as the public file: `ocrz-lm-eval --corpus DIR
--order 7 --min-count 10 --value-bits 4 --lexicon-bits 16 --lm-out F`, the
corpus split holding out the usual half of the books by name hash. Build 3
min 38 s wall at idle priority, peak RSS 3.5 GB; file 16.6 MB (public 10.8 MB).

Default decoder settings (weight 0.22, bonus 0.25, width 16, lattice beam 5),
paired against the public LM file:

| Model | BnL validation | NOD pages |
|---|---|---|
| run 7 | 2.029% -> 1.969% (-0.060, CI -0.119 to -0.005, p = 0.044) | 2.568% -> 2.546% (-0.022, CI -0.043 to -0.001, p = 0.035) |
| ft-expanded | | 2.524% -> 2.472% (-0.052, CI -0.073 to -0.031, p = 0.0001) |

More modern English text helps both sets, French and German newspapers
included, but by a few hundredths of a point: the language model is not
where most of the remaining NOD gap to Tesseract (1.52%) lives.

## Where the NOD gap goes, and a gutter fix (2026-10-22)

`tools/error-breakdown` (core in `tools/error_classes.zig`, CLI
`ocrz-error-classes`) cuts each page's optimal character alignment into edit
regions and classes them: spacing, case, punctuation, diacritics (each when
the two sides are equal after removing that difference), then long densely
edited blocks (12+ scalars, edits on half or more): moved when half of their
8-scalar shingles occur in the other text, else omission, insertion or
garbled; the rest are digits or letters. Edit runs fewer than 3 matching
scalars apart are one region, because the optimal alignment of two unrelated
stretches (a paragraph read out of order) substitutes most characters and
matches spaces by chance; unmerged, a moved paragraph splinters into small
"letter" errors. Class edits add up exactly to the `ocrz score` count; the
wrapper checks this on every page and fails otherwise (it held on all 322).

NOD, ft-expanded with the public LM, against Tesseract-best (CER points):

| Class | Tesseract | ocrz before | ocrz after the fix |
|---|---|---|---|
| moved | 0.12 | 0.61 | 0.35 |
| letters | 0.30 | 0.56 | 0.45 |
| insertion | 0.20 | 0.29 | 0.31 |
| punctuation | 0.35 | 0.24 | 0.24 |
| garbled | 0.03 | 0.23 | 0.19 |
| digits | 0.14 | 0.21 | 0.18 |
| case | 0.18 | 0.20 | 0.23 |
| omission | 0.10 | 0.12 | 0.19 |
| spacing | 0.09 | 0.03 | 0.03 |
| diacritics | 0.02 | 0.02 | 0.02 |
| total | 1.52 | 2.52 | 2.18 |

Half of the one-point gap was reading order. The largest moved regions were
justified lines read word by word in the wrong order: XY-cut took any empty
column at least a line height wide as a gutter, and a paragraph's short last
line leaves the area right of it empty, so a wide word space in the line
above ran through the whole two-line block. A vertical cut in a region taller
than 1.5 lines now needs ink on both sides of the gap over more than 1.5 line
heights of rows (`gutterSupported`), unless the gap is at least 3 line
heights wide (never a word space; also empty space inside pictures, which the
picture tests rely on). Single-line regions may still be cut anywhere, since
left stays before right. `headingSplit` ignores one-line sides.

Result: NOD 2.524% -> 2.184% (ocrz-paired, pages: -0.340, CI -0.494 to
-0.196, p = 0.0001; 131 pages better, 47 worse; worst regression h011, an
errata sheet photographed on black, 28 -> 138 edits). The gap to Tesseract is
now 0.66 points. Synthetic held-out pages (200 each, IoU 0.5):

| Set | Precision | Recall | Splits | Merges |
|---|---|---|---|---|
| clean | 0.62 -> 0.85 | 0.82 -> 0.89 | 1,747 -> 720 | 0 -> 0 |
| clean, text weights | 0.59 -> 0.87 | 0.89 -> 0.97 | 2,018 -> 666 | 0 -> 1 |
| (monospace) | 0.15 -> 0.62 | 0.51 -> 0.91 | 1,643 -> 460 | |
| damaged | 0.47 -> 0.66 | 0.72 -> 0.77 | 2,322 -> 1,174 | 28 -> 135 |
| damaged, text weights | 0.50 -> 0.70 | 0.78 -> 0.85 | 2,602 -> 1,342 | 29 -> 121 |

Cost: no measurable change in read-page time (322 NOD pages, 24 jobs: 39 s
before and after); one more pass over a region's rows per candidate gap at
least a line height wide.

Build hazard found on the way: the dev environment exported one
ZIG_LOCAL_CACHE_DIR per project, inherited by every git worktree's commands.
Zig keys a cache entry by the root source's path relative to the build root
and records dependencies by absolute path, so the main checkout was served a
binary built from a worktree's unchanged sources (`compile lib ocrz ...
cached` after an edit). The dev shell now gives each checkout its own
directory under the inherited one (`tools/zig-cache-dir`, tested by
tests/tools/zig_cache_dir_test). Measurements taken from the main checkout
while worktrees were building may have used such binaries; the numbers above
were all taken with fresh caches.

## Line height on picture pages (2026-10-22)

After the gutter fix, a086 (an engraving above and below text) was still read
word by word: its line height estimate was 9 px against lines about 36 px
tall, so every word space passed as a gutter. `estimateLineHeight` takes the
median of text-row run heights in vertical strips, twice: before and after
erasing components far larger than a line. The first estimate was right (23);
erasing the engraving's connected frame left its hatching as hundreds of
short runs, and the second median fell to 9 (j071, figures of chair caning:
6 and 5). The second estimate is now the height-weighted median (the height
below which half the run rows lie) of runs no taller than 4 first
estimates: hatching makes most runs, text makes most rows. The first stays a
plain median, because there a picture adds a few very tall runs that a
weighted median would follow (the engraving tests). A page that is mostly
hatching would still fool it.

NOD, ft-expanded with the LM: 2.184% -> 1.715% (paired -0.469 points, CI
-0.852 to -0.195, p = 0.0001; 61 pages differ; largest regression h011
138 -> 196). Tesseract-best: 1.52%, so the gap is 0.19 points.

| Class (CER points) | Tesseract | gutter fix | + line height |
|---|---|---|---|
| letters | 0.30 | 0.45 | 0.40 |
| insertion | 0.20 | 0.31 | 0.26 |
| punctuation | 0.35 | 0.24 | 0.25 |
| moved | 0.12 | 0.35 | 0.24 |
| case | 0.18 | 0.23 | 0.22 |
| digits | 0.14 | 0.18 | 0.16 |
| omission | 0.10 | 0.19 | 0.07 |
| garbled | 0.03 | 0.19 | 0.07 |
| spacing | 0.09 | 0.03 | 0.03 |
| diacritics | 0.02 | 0.02 | 0.02 |
| total | 1.52 | 2.18 | 1.71 |

Synthetic held-out pages (IoU 0.5), after the gutter fix -> now: clean P
0.85 -> 0.91, R 0.89 -> 0.90, splits 720 -> 499; clean text weights P 0.87
-> 0.92, R 0.97 -> 0.98; damaged P 0.66 -> 0.76, R 0.77 -> 0.79, merges
135 -> 145; damaged text weights P 0.70 -> 0.74, R 0.85 -> 0.86, merges 121
-> 115.

## Fine-tune on private born-digital PDF lines (2026-10-22): no gain

Two matched 2,000-step continuations of ft-expanded (steps 18,500 to 20,500,
same seed, binary and schedule): control with BnL antiqua lines at
real_fraction 0.1; treatment with BnL plus the 50,472 private PDF lines
pooled at real_fraction 0.35 (BnL's share about 0.09, PDF lines about
0.26). Read with the LM and the gutter-fixed layout:

| | BnL validation | NOD |
|---|---|---|
| ft-expanded | 2.176% | 2.184% |
| control | 2.044% | 2.190% |
| PDF lines | 2.217% | 2.224% |

Control minus ft-expanded: BnL -0.132 (CI -0.200 to -0.071, p = 0.0001), NOD
+0.006 (p = 0.72). PDF minus control: BnL +0.173 (CI +0.099 to +0.248, p =
0.0001), NOD +0.034 (p = 0.24). The PDF crops are clean 300 dpi renders, the
trainer applies only polarity to real lines, and the treatment also cut the
synthetic share from 0.9 to 0.65. Next: degrade the PDF crops with the
synthetic damage pipeline (real layouts and fonts, synthetic damage) and give
each --real directory its own share. The control model (2,000 more BnL steps)
is a free BnL gain; it is public-track and kept with the private models.

## Tables set as lists (2026-10-22)

Genealogy pages (h027, h036) set numbered children as a two-column table:
"6. Hannah," then a wide space, then "married Barnabas Terrill." The space has
text on both sides on every row, so it passed as a gutter and the names were
read before the marriages; the answer key and Tesseract read row by row. A
supported vertical gap is now refused when a side is at least one line height
wide (a word fits) but narrower than 6 line heights (no text column is):
`tableSide`. Sides under one line height (a dashed column rule) do not count.
NOD 1.715% -> 1.677% (paired -0.038, CI -0.079 to -0.003, p = 0.047; 31
pages differ); synthetic clean P 0.91 -> 0.92 (splits 499 -> 407), damaged P
0.76 -> 0.78. Gap to Tesseract: 0.16 points.

## Line confidence threshold (2026-10-22): unchanged

read-page drops lines whose mean best-class probability is below 0.6 (set
from BnL). Swept on NOD after the table rule: 0.65 -1.614% (-0.063, p =
0.0003), 0.7 1.587% (-0.090, p = 0.0002), 0.75 1.623% (p = 0.17), 0.8 1.786%
(+0.109). On the synthetic held-out pages, which chose nothing so far and so
serve as the tuning set, higher thresholds do not help: clean text weights
2.40% at 0.6 to 0.7, 2.45% at 0.75; damaged text weights 25.95%, 26.07%,
26.25%, 26.46%. Picking 0.7 from NOD would tune on the test set, so the
default stays 0.6. A tuning set of real pages (not NOD) would settle it.

## Lines read as a lone stroke (2026-10-22)

Readings had 80 lines that were only "I", "l", "|" or "1" (page edges,
column rules, gutter shadows kept as lines); the NOD answer keys have one
such line in 322 pages, Tesseract 19. read-page now drops a line whose whole
reading is one of I l | 1 ! (`isStrokeNoise`, tested as a classifier over
sets). NOD 1.677% -> 1.650% (paired -0.026, CI -0.040 to -0.015, p =
0.0002); synthetic pages +7 edits (clean) and +16 (damaged) of 663,365
characters. With the private-track LM, NOD was 1.624% before this filter.

### Third arm: is it the PDF lines or fewer synthetic lines?

The treatment above raised real_fraction to 0.35, cutting synthetic lines
from 90% to 65%. A third arm (ftx-bnl35) trained on BnL lines only at
real_fraction 0.35, otherwise identical. BnL validation: 1.981%, better than
the control (2.044%; -0.062, CI -0.121 to -0.005, p = 0.047), so fewer
synthetic lines did not hurt. The PDF arm is +0.235 worse than it (CI +0.158
to +0.315, p = 0.0001): the clean born-digital crops themselves cost BnL
accuracy. NOD, read with the current layout: ft-expanded 1.650%, ftx-bnl35
1.665%, control 1.672%, PDF 1.690%, all within noise of each other (p > 0.8).
More BnL weight (ftx-bnl35) is the best BnL model so far and is public-track.

## Small capitals (2026-10-22)

Of the case edits on NOD (1,095, 0.22 points), 1,034 were words where the
reading has capitals and the answer key lowercase: names and headings set in
small caps (a full capital, then capitals cut near x-height) read as
"CHARLES BOOTH" for "Charles Booth". The recognizer reads the letter shapes
correctly; only their size says lowercase. src/small_caps.zig restores the
case from the ink after decoding:

- Each character of the word layer's reading is aligned (case-insensitive
  Levenshtein) to the best CTC path, whose emission frames map back to crop
  columns (`recognize.pathGlyphs`). The reading's words and case decide, the
  path supplies positions: the path itself often reads small capitals as
  lowercase ("BARNABAs HoRTON"), and pairing on path words caught a third of
  what this catches.
- Columns shift left by a quarter of each glyph's width (CTC emits late in
  the columns it covers) and are trimmed by an eighth at each edge. Letters
  measured tall or short as their shapes say (ascenders b d f h k l against
  a c e m n o r s u v w x z), 60 NOD pages: 0.850 at the emission midpoints,
  0.980 shifted and trimmed.
- A word of capitals whose later capitals (lower median) stand under 0.85 of
  its first is a capitalized word in small caps. Capitals-only words whose
  upper-median height is that short beside those full capitals read
  lowercase ("First Settlers in this Country"). Lines without a
  small-cap word led by a full capital are left alone: the answer keys keep
  capitals for small-cap emphasis in running text ("The CASK, in which",
  "His WALKING STAFF").

NOD (ft-expanded, public LM): 1.650% -> 1.420% (paired -0.231 points, CI
-0.304 to -0.165, p = 0.0001; 51 pages better, 1 worse by 2 edits). Against
Tesseract-best (1.520%): -0.100 points, CI -0.333 to +0.131, p = 0.39, so
ahead but not yet significantly. Cost: none measurable (30 pages, one core,
ReleaseFast: 1.17 s/page with and without). Not yet applied to read-line,
so BnL line scores are unchanged.

## Lines read concurrently (2026-10-22)

read-page now reads a page's lines on worker threads (PageOptions.threads,
`--threads N` on the CLI, `threads` in ocrz_read_options; default 0, one
per CPU core, capped at the line count). Each worker takes the next line
index from an atomic counter and results land by index, so the text is the
same for any thread count: unit test over 0, 1, 2, 3, 8 and 64 threads, and
all 322 NOD readings byte-identical to the one-thread run. WASM and other
single-threaded builds read in the caller (the spawn code is compiled out).

Latency per page (30 NOD pages, ReleaseFast, LM on, 128-core host): 1.13 s
with 1 thread, 0.74 s with 2, 0.56 s with 4, 0.49 s with 8, 0.47 s with 16,
0.49 s with all cores. The floor is the serial part: deskew and layout take
0.41 s per page (ocrz-layout alone); startup with the LM is 50 ms. Profile of
that 0.41 s: Sauvola ink mask 35%, XY-cut 27% (almost all column counts
walking the mask column by column), deskew 38% (skew search 27%, rotation
11%). Batch runs should pass `--threads 1` and run one process per core;
24 processes with a thread per line each oversubscribed the host (17 min of
system time for one NOD pass).

For a fair comparison with Tesseract, report time per page on one core,
time per page with each engine's own threading (Tesseract: OpenMP inside
the LSTM), and pages per minute with every core busy.

### Page-level work threaded, inference buffers reused (2026-10-22)

The serial floor after threading lines was deskew and layout. Changes, each
checked to leave every NOD reading byte-identical (one thread and all
threads):

- Sauvola ink mask by sliding windows (per-column window sums, then a
  running sum across columns) instead of two u64 integral images of
  (w+1)(h+1) entries (39 MB each on a 1850 x 2621 page, built twice per
  page); rows split across threads. A test keeps the integral-image version
  as the reference and requires bit-identical masks.
- Skew search scores candidate angles on threads (own bins per angle, then
  the same first-maximum choice); rotation splits rows.
- XY-cut column counts from column prefix sums (two lookups) instead of a
  walk down the mask; headingSplit counted every column again at every gap
  between lines. removeRules scans vertical runs a row at a time.
- 8-bit PGM decodes by copying (the luma arithmetic was the identity there).
- The recognizer's forward pass for reading (model.infer) keeps two
  ping-pong activation buffers and one im2col and argmax buffer per worker,
  reused across lines, instead of the training trace that kept every
  layer's activations (tens of MB per line, page-faulted in fresh on every
  line; munmap in a threaded process costs about 10 ms each). A test requires
  infer's logits to equal forward's exactly for all three architectures.
- Automatic thread count capped at 16 (parallel.max_auto_threads).

Per page, same 30 NOD pages, ReleaseFast, LM on (128-core host, load ~10):

| | 1 thread | own threading | 
|---|---|---|
| ocrz before today | 1.13 s | n/a |
| ocrz now | 0.93 s | 0.275 s (16 threads; 0.36 s on 4) |
| Tesseract 5.5.3 best, eng | 2.29 s (OMP_THREAD_LIMIT=1) | 1.67 s (default OpenMP), 1.72 s on 4 |

Throughput, all 322 NOD pages, 64 processes of one thread each: ocrz 17.1 s
(1,132 pages/min), Tesseract 19.8 s (978 pages/min). With 322 pages over 64
processes the slowest pages decide the wall time, so this measures the tail
more than steady throughput; per-page CPU is 2.5x lower for ocrz. Peak RSS
for one page: 97 MB on one thread, 418 MB on 16 (per-worker buffers).

### Small capitals on BnL lines: the answer keys disagree (2026-10-22)

Applied to read-line, the small-caps rule changed 2 of 1,015 BnL validation
lines, both for the worse (2.176% -> 2.219%, p = 0.50): BnL keeps small caps
as capitals ("HERTERT, propriétaire à Eich", a name in small caps), where
NOD lowercases them ("Charles Booth"); and a Latin inscription in capitals
with a taller first letter ("NON VVLTVS INSTANTIS TVRANNI") read as small
caps. read-line is left without it. Which convention ocrz outputs is a
policy choice for SCS (the PLAN's small-caps label item): NOD-style case
restoration, BnL-style capitals, or an output option.

## Small capitals as an output choice (2026-10-22)

The answer keys disagree on small capitals: NOD lowercases them ("Charles
Booth") and BnL keeps them as capitals. The engine therefore separates
detection from spelling. Detection (small_caps.zig) is unchanged; the caller
picks how detected runs are written (`--small-caps`, `ocrz_read_options.small_caps`):

| Mode | "CHARLES BOOTH," on the page | Notes |
|---|---|---|
| keep (default) | CHARLES BOOTH, | the reading as the recognizer gives it; no glyph measurement runs |
| lower | Charles Booth, | NOD's convention |
| tag | `<sc>Charles Booth</sc>,` | inside the tag, capitals are full capitals and lowercase letters small capitals, as CSS font-variant: small-caps draws them; `&`, `<`, `>` are escaped everywhere |

Tag mode keeps lowercase inside the run, so a reader can still tell a full
capital from a small one; uppercasing inside the tags gives the BnL form and
stripping them gives the NOD form. Punctuation around a word stays outside
its run, and consecutive small-capital words share one run.

Checks on the 322 NOD pages (one thread, public LM): keep is byte-identical
to the readings before small caps existed (1.650%); lower is byte-identical
to the 1.420% readings; tag with the tags stripped and entities unescaped is
byte-identical to lower on every page (146 lines carry a run). NOD scores
now use `--small-caps lower`, the convention of that answer key. Tesseract
5.5.3 with the best (LSTM) models wrote no font or style attributes in hOCR
with hocr_font_info=1 on the one page tried.

The rule was tuned and scored on NOD pages, so its accuracy elsewhere is
unmeasured; rendered small-capital lines with known runs are the planned
check (PLAN.md).

## Small capitals off NOD: rendered lines with known runs (2026-10-22)

tools/synth_small_caps.zig (ocrz-synth-small-caps) renders lines in
held-out fonts from held-out books with small capitals at known places:
capitals scaled to the font's x-height (render.smallCapScale), set as names
(1-3 words, "Charles Booth"), headings (the whole line, short words without
a full capital), emphasis (one word in running text) or plain lines (no
small capitals, sometimes a word in full capitals). Truth is in tag form.
Lines are read with `read-line --small-caps tag` and the public LM; words are
aligned case-insensitively and each aligned word is scored on whether it was
marked (600 lines, seed 11, 161 held-out fonts, 15 held-out books).

| Rule | Precision | Recall (name / heading / emphasis / all) | False marks |
|---|---|---|---|
| As tuned on NOD | 0.996 | 0.438 / 0.448 / 0.000 / 0.419 | 1 of 2,909 words |
| + mixed-case words, + emphasis | 0.997 | 0.534 / 0.524 / 0.229 / 0.511 | 1 of 2,909 words |

Two changes came from the misses. First, the word layer often reads small
capitals as a mix of capitals and lowercase ("ConQUESTs", "WisON"), and the
rule skipped any word with a lowercase letter. It now takes words with at
least as many capitals as lowercase letters after the first. Second,
emphasis ("The CASK, in") is judged against the capitals that start the
line's capitalized words. Tag mode marks it; lower mode writes it in
capitals, as NOD's answer key does.

On NOD (lower mode) the two changes give 1.420% -> 1.388% (paired -0.032
points, 95% CI -0.048 to -0.018, p = 0.0001). 23 pages are better and 1 is
worse: b027 by 4 edits, where "GROUP" became "group".

The larger gap is reading, not marking. Ordinary words in these lines are
misread (no case-insensitive match) 2.5% of the time (75 of 2,984);
small-capital words 41.6% (435 of 1,046). The recognizer was never trained
on small capitals; the renderer can now make them for training.

## Training on small capitals: a matched fine-tune pair (2026-10-23)

Two 2,000-step fine-tunes of ft-expanded (steps 18,500 to 20,500, seed 31,
the same fonts, books, real lines and options as ft-expanded) that differ
only in `--set small_caps`: 0.1 (one line in ten set with names, headings or
an emphasized word in small capitals, src/synth/small_caps_lines.zig) or 0
(the control, so the extra steps get no credit). Both were read with the
public LM; NOD with `--small-caps lower`, the 600 rendered small-caps lines
(161 held-out fonts, 15 held-out books) with `--small-caps tag`.

| | small-caps recall | precision | small-caps words misread | ordinary words misread | NOD | BnL validation |
|---|---|---|---|---|---|---|
| ft-expanded | 0.511 | 0.997 | 435 / 1,046 (41.6%) | 75 / 2,984 (2.5%) | 1.388% | 2.176% |
| control (small_caps 0) | 0.487 | 0.997 | 422 (40.3%) | 72 (2.4%) | 1.404% | 2.044% |
| ftsc-10 (small_caps 0.1) | 0.826 | 0.994 | 180 (17.2%) | 84 (2.8%) | 1.412% | 2.005% |

By line kind, ftsc-10 finds 0.844 of name words (control 0.502), 0.859 of
heading words (0.508) and 0.295 of emphasized words (0.171); false marks
rise from 1 to 4 in 2,910 unmarked words.

Paired (ocrz-paired, 10,000 resamples, seed 1):

| | NOD | BnL validation |
|---|---|---|
| control - ft-expanded | +0.016 (CI -0.039 to +0.098, p = 0.83) | -0.132 (CI -0.200 to -0.071, p = 0.0001) |
| ftsc-10 - control | +0.008 (CI -0.076 to +0.072, p = 0.89) | -0.038 (CI -0.109 to +0.026, p = 0.31) |

Training on small capitals cuts small-caps misreads from 40% to 17% and
raises detection recall from 0.49 to 0.83 on lines the model never saw,
without a measurable change on either real-scan set. The extra 2,000 steps
alone improve BnL validation by 0.13 points and leave NOD unchanged. The
rise in ordinary-word misreads (72 to 84 of 2,984) is unpaired and small;
it needs a larger rendered set before it counts. NOD page swings are the
usual unstable pages (h011 -156 edits, j043 +75). Cost: none at inference
(same architecture and size); about 12 minutes of GPU time per fine-tune.

### Per-line language-model weight: little room at 0.12 (2026-11-03)

With full-a13r read at weights 0.08, 0.12 and 0.22, the best weight per
page would give 10.815% historical (-0.21 against 0.12), 4.823% BHL
(-0.08), 2.663% UNLV (-0.07) and 0.897% NOD (-0.04), but much of that is
the noise of choosing the lowest of three readings per page. Per
historical collection, 0.12 is best or within 0.02 points everywhere
(vd-sbb 9.95 / 9.97 / 10.35, setaf-vingle 22.72 / 22.58 / 22.78, ocr17
5.63 / 5.47 / 5.51, fondue16 7.05 / 6.97 / 7.25, setaf-romain 9.51 /
9.34 / 9.48). The 2026-10 split (BnL 0.08, NOD 0.22) came from the older
default of 0.22 and other models; at 0.12 no set or collection shows a
weight it clearly prefers, so a per-line rule has little to find.
