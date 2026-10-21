# Layered reading pipeline

Proposed by BDFN on 2026-10-21. Reading is treated as a chain of separate
transformations. Each one can be tested on its own, swapped out, and weighted.
Each layer passes its findings and its evidence up to the next.

## Layers

1. **Layout** finds lines. It reports each line's geometry (box, baseline, x of
   the left edge relative to its column, gap to the previous line), not just a
   crop.
2. **Glyph recognizer** (script-specific, language-agnostic). It emits a
   character lattice in visual order: a graph over frame positions whose edges
   are character strings with scores. Alternatives of different lengths
   (rn/m, cl/d) sit side by side over the same frames.
3. **Word layer** (language-specific). It rescores the lattice with a
   character LM, a lexicon and word shape, and keeps its own ranked
   alternatives.
4. **Bidi/ordering** (script-specific). It converts visual order to logical
   order for RTL scripts. It is the identity for Latin.
5. **Line joiner.** From geometry it decides whether a break is a paragraph
   break or a line continuation. An indent is read from geometry, not encoded
   as blanks.
6. **Dehyphenator** (language-specific, context-aware). It decides whether a
   line-end hyphen is soft (join) or hard (keep, e.g. "diet-" before "he").
7. **Output** is the final text plus a provenance record: for each span, the
   decisions and scores that produced it, from each layer.

Each layer's contribution is a weighted score (log-linear), so weights can be
tuned per layer. This is the standard design of speech recognizers, for
example Kaldi's composition of acoustic, lexicon and grammar models.

## Decisions

- Close design choices are settled by experiment, not argument (BDFN). The
  recognizer-to-word-layer contract is decided by two parallel experiments,
  lattice against top-k per position. Each reports oracle CER, decoded CER,
  bytes per line and time over BnL validation, with the decoder settings held
  fixed.
- Provenance is kept by confidence band (BDFN). Standard mode drops the
  evidence for decisions that were clear, and keeps it for the ambiguous
  ones, which ride along to inform the higher layers. Debug mode keeps
  everything. "Clear" is measured by the margin between the best and second
  reading, so a decision whose best reading itself scores very low (junk, a
  picture, an unknown script) is not clear. It is kept and flagged, because
  that is where errors concentrate. Every decision still keeps a few-byte
  summary (best reading, runner-up, margin). A dropped trail is recoverable:
  reading is deterministic, so rerunning the same image with the same model
  in debug mode regenerates it. Confidently wrong readings are found by
  scoring against ground truth and by calibration checks (does a 99% margin
  mean 99% correct?), then traced that way.
- RTL detection combines two cues (BDFN): the line's alignment within its
  column (right-aligned among left-aligned lines) and its characters (glyph
  recognizer output in a Hebrew or Arabic script). Neither alone suffices:
  right-aligned English exists (dates, signatures), and justified RTL text has
  no alignment cue.

## Confusable-pair training

Targeted synthetic lines with dense ambiguous pairs (rn/m, cl/d, li/h, ri/n,
vv/w, in/m), plus a tracking augmentation that tightens letter spacing until
glyphs touch. The glyph images are enriched, but the label text stays drawn
from real word frequencies, so the recognizer's implicit character prior does
not drift. Measure confusion counts for these pairs on BnL and NOD before and
after.

## Quotation marks

The recognizer reports the quotation marks that are printed: straight or
curly, German low-9 („ ‚), guillemets (« » ‹ ›). The opening low quote is
evidence for the language layer (German, Polish, Czech, Dutch), so it is not
thrown away early. Folding is an optional output layer, off by default.

Scoring reports two numbers for every engine. The strict one compares
characters as printed. The folded one maps every quote-like character to its
straight form first, because answer keys are inconsistent (NOD mixes
straight and curly quotes from page to page). Fold table: ‘ ’ ‚ ‛ ′ and ' to
'; “ ” „ ‟ ″ and " to "; « » ‹ › kept as they are, since a key that writes
them differently is rare and folding them would hide « read as <<. The
apostrophe and the right single quote are the same typographic mark, so ’
and ' are equal in the folded score.
