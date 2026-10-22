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
