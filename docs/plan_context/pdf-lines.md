# Born-digital PDF lines (private track)

Real page layouts with exact truth come from the born-digital PDFs in BDFN's
private collection: the PDF's text layer is the transcription and a 300 dpi
grayscale rendering of the page is the image. Everything this produces stays
in the gitignored `corpus/private/pdf-lines/` and only private-track models
may train on it (INTENT.md).

## Method

`tools/pdf-lines LIST OUT` (logic in `tools/pdf_truth.zig`, file handling in
`ocrz-pdf-lines`) samples 8 pages of each PDF and classifies the document from
poppler's outputs. A page is image-backed when its images cover at least 85%
of it; a page carries text when its text layer has at least 50 non-space
characters. An OCR-layer font (GlyphLessFont), or at least as many image-backed
pages as pages with drawn text, makes the document a scan: `scanned-ocr` if
most of those pages carry text, else `scanned`. Text over a full-page image is
checked by rendering the page with Ghostscript with and without its text
(`-dFILTERTEXT`): identical renders mean an invisible OCR layer, a difference
means text drawn over a picture (illustrated books), which counts as drawn
text. Otherwise the document is `born-digital` if a quarter of the sample has
drawn text, else `no-text`. Scans are only listed in `documents.tsv`, for later
use as unlabeled real scans.

From each born-digital document up to 12 pages spread over the book are
rendered with `pdftoppm -r 300 -gray`; pages whose images cover half the page
or more (figures, plates, inserts) are skipped. Each line of `pdftotext
-bbox-layout` becomes a crop of its box plus margins (0.2 of the line height
above and below, 0.4 at the ends), each margin shrunk to half the gap to the
nearest neighbouring line. Word pieces less than 0.1 line heights apart are
joined without a space (pdftotext breaks words at font changes, as in faux
small capitals). Ligature code points become their letters, no-break spaces
become spaces, soft and non-breaking hyphens become hyphen-minus. A line is
rejected for U+FFFD or private-use code points (unmapped glyphs), control
characters, characters outside the recognizer's alphabet, fewer than two
visible characters, a height outside 3 to 60 pt, being narrower than tall,
leaving the page, words out of order, overlapping another line's box, no ink
in its rendered crop (invisible or hidden text; this check reads pixels, not
the text layer), or repeating a text already taken from the same document
(running heads). Lines are written as `ID.pgm` + `ID.txt`, the trainer's
`--real` format, with a manifest of source sha256, page, line, class, font
names, size and text. Documents are keyed by the sha256 of their bytes, so
duplicate files are processed once and an interrupted run resumes.

`tools/pdf-lines-cer OUT MODEL` reads lines back with a model and reports the
CER distribution; a line read far from its truth usually has bad truth (a
wrong glyph-to-Unicode mapping, text drawn elsewhere). With `--select MAX` it
links the lines at or below that CER into `OUT/train/` for `ocrz-train --real`.

`tools/pdf-lines-overlap OUT` runs the evaluation-overlap gate (`ocrz-overlap`,
word 8-grams against NOD and the BnL test and validation lines) over the line
texts in page order, so n-grams span consecutive lines, and lists the ids it
removes in `OUT/excluded.txt`. `--select` leaves those out, and drops every
line of a document whose lines pool above `--max-doc-cer` (default 0.25).
Lines are mapped back from the gate's filtered copy by a line diff; when two
identical texts sit next to different neighbours the diff may name the wrong
one of the pair.

## First pass (2026-10-21)

The first 200 PDFs of the collection in a fixed pseudo-random order (sorted
by the MD5 of their paths), 20 pages per born-digital document, 4 jobs at nice
19 with idle I/O, stopped by the 50,000-line cap after 172 documents: 119
born-digital, 31 scanned with an OCR layer, 21 scanned, 1 without text. 98
documents gave 50,905 lines (mean crop 1,105 x 59 px, 52 characters; 440 font
names), in 9 min 10 s; reading them back with run7 took 18 min 40 s. Rejected
lines by reason: replacement character 8,103 (three documents without a
usable Unicode mapping account for nearly all), duplicate 3,812, overlapping
box 3,214, short 2,170, narrower than tall 1,786, outside the alphabet 1,459,
control character 458, off the page 254, no ink 313, private use 188, word
order 102, height 56; pages rejected whole: mostly figures 395, no text layer
42, rotated 4.

Read back with run7, 70.7% of the lines have no error and the pooled CER is
1.81%; 0.8% of lines are above 50%. Per line the distribution falls off steadily, with no second mode. Per
document, 69 of 98 pool below 2%, 23 between 2% and 10%, 5 between 10% and
25%, and one at 54% (five lines set in a small-capitals font whose text layer
is mixed case). Before rotated pages were rejected two
documents read at 91% and 93% (every crop beside its text); that is the
failure the document-level filter exists for. Among single lines above 50%
the causes seen were symbol fonts mapped to letters, small capitals whose
text layer is lower case, table rules inside the crop and model errors on
clean crops, so the line threshold for training is set loosely (0.5) and the
document threshold does the main filtering. The overlap gate removed 1 line, on a
common phrase ('the time had come to go to the') that one NOD page also
has. 50,472 lines were selected.

Disk: 3.3 GB of PGM (499 MB on the compressed ZFS dataset). A full pass over
the roughly 1,236 PDFs at the same settings would give about 365,000 lines,
24 GB of PGM (about 3.6 GB on disk), about 70 minutes of extraction and 2.3
hours of read-back. The trainer loads every real line into memory
(`loadRealLines`), about 66 KB per line at 300 dpi, so 50,000 lines need about
3.3 GB and a full pass would need lines stored nearer the model height or a
streaming loader.
