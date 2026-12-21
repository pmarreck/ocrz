# Training sources

Every input that shapes a trained model (recognizer weights, language models,
label priors) is listed here before it is used, with its license and the
duties it brings. The owner reserves commercial use of the models under
the [project license](../LICENSE), so share-alike, non-commercial and
no-training terms matter; a source with any of them needs SCS's approval and a
note here. Evaluation-only data (never trained on) is listed at the end.

Whether a trained model is a derivative of its training data is legally
unsettled; the ledger exists so that what any model saw can be answered later.

## Sources

| Source | What it supplies | License | Duties | Used by |
|---|---|---|---|---|
| Fonts in the `training-fonts` flake package (35 nixpkgs packages, pinned by flake.lock): Liberation, DejaVu, EB Garamond, Courier Prime, Linux Libertine, Crimson, Source Serif/Sans/Code Pro, IBM Plex, Roboto, Roboto Slab, Open Sans, Lato, Merriweather, Fira, Fira Code, Inconsolata, Cantarell, Junicode, CM Unicode, Alegreya, Alegreya Sans, Vollkorn, Overpass, Montserrat, Raleway, Old Standard, Libre Baskerville, Libre Caslon, Libre Bodoni, Cormorant, Gentium, Andika, Anonymous Pro | Glyph shapes for synthetic lines | OFL-1.1, except Roboto Slab and Open Sans (Apache-2.0) and DejaVu (Bitstream Vera, "free" in nixpkgs) | None for rendered images; the fonts themselves are not shipped | All recognizer models |
| UnifrakturMaguntia, UnifrakturCook (Google Fonts) | Fraktur glyphs | OFL-1.1 | As above | Run 4 and later |
| Freie Fraktur collection (gin.g-node.org/TheChymera/freie-fraktur, fetched 2026-10-30), six faces that have long s: Frankendeutsch, Koch Fette Deutsche Schrift, Offenbacher Schwabacher, Renata Schwabacher (Peter Wiegel), UnifrakturCook Light, UnifrakturMaguntia16 (16th-century umlauts as a small e above); sha256 in corpus/cache/models/fonts/freie-fraktur-ls.tsv | Fraktur and Schwabacher glyphs with long s | OFL-1.1 (license documents in the collection; the Wiegel fonts' name tables say GPL and OFL) | As above | Fine-tunes fa13-fk and fa13-fkw (2026-10-30) |
| Project Gutenberg books in `tools/text_corpus.manifest`: 45 mostly English books | Text of synthetic lines; character language model; label priors | US public domain | Strip Gutenberg headers and the trademark name (src/synth/text.zig does); public domain status outside the US is not guaranteed by Gutenberg | All models so far |
| Project Gutenberg, 72 books added 2026-10-21 (12 each German, French, Dutch, Spanish, Italian, Portuguese; commit 042bcf6) | As above, multilingual | US public domain | As above | Models started after commit 042bcf6 (2026-10-21 09:33) |
| GT4HistOCR (zenodo.org/records/1344132, GT4HistOCR.tar, 4,025,354,240 bytes; 313,173 lines in 5 sub-corpora: dta19 39 books, RIDGES-Fraktur 20, EarlyModernLatin 12, Kallimachos 9, RefCorpus-ENHG-Incunabula 9); sampled by tools/prepare-gt4histocr (at most 250 lines a book, seed 1) into corpus/cache/real/gt4histocr-250 | Real scanned Fraktur, Schwabacher, incunabula and Latin lines with diplomatic transcriptions (long s kept; other old forms folded by tools/gt4histocr-label; lines with abbreviation marks outside the charset left out) | CC-BY-4.0 per the Zenodo record, CC-BY-SA-4.0 per the README inside the release; ShareAlike's reach to a trained model is unsettled, so the stricter reading is recorded | Attribution: Springmann, Reul, Dipper, Baiter (2018), Ground Truth for training OCR engines on historical documents in German Fraktur and Early Modern Latin | Experiments from 2026-10-31 |
| BnL ground truth newspapers before 1878, antiqua lines outside the test and validation residues (17,252 lines; `tools/prepare-bnl-eval SPLIT=train`) | Real scanned training lines | CC0-1.0 | None | Run 6b and later |
| Generated reader marks on transparent backgrounds (224 so far, 2026-10-21); generator, terms and cost in the untracked docs/private/ notes | Highlighter, pen and pencil marks and short handwritten notes laid over synthetic pages | See the private notes | Generated images are not committed; each batch is vetted by SCS before use; handwritten text in a mark is a label only after vetting | None yet |
| Every font on the two development machines (Linux: fontconfig's fonts, mostly nixpkgs `google-fonts` and `noto-fonts`; macOS: system, supplemental, downloaded and user-installed fonts), inventoried 2026-10-21; see "Font inventory" below | Glyph shapes for synthetic lines | Each font's own terms, recorded per face; 5,722 faces open, 881 unclear, none forbidding training | Per SCS's font decision (INTENT.md): fonts are used for training only, never committed or shipped; an explicit no-training term would exclude a font | Models trained with `--font-list` (ft-expanded on) |
| SCS's private collection: about 1,000 EPUB and 1,200 PDF books, personal PDF documents, a text-file archive and a photo library, inventoried 2026-10-21 (locations in the untracked docs/private/ notes) | Private track only: EPUB text for the language model and synthetic lines; born-digital PDF pages with their text layer as exact truth; text-bearing photos with pseudo-labels | Private; mostly copyrighted | Never committed or shipped; models trained on it are private-track models; overlap with every evaluation set is removed before use; personal documents (letters, deeds, tickets) are not used as language-model text | None yet |

## Models

| Model | Sources |
|---|---|
| run1 to run5, ablations, architecture comparisons, polarity fine-tunes | Fonts (Fraktur fonts from run 4 on), the 45 Gutenberg books |
| run6a | Fonts with Fraktur, the 45 Gutenberg books (corpus loaded before the multilingual books arrived) |
| run6b | As run6a, plus BnL antiqua training lines |
| full-a13r (browser recognizer, 32 px, 2026-10-31) | The 45 Gutenberg books, expanded font selection and Freie Fraktur, BnL antiqua and sampled GT4HistOCR lines with normalized labels. See [recipe](plan_context/experiments.md#height-alone-at-16500-steps-full-a17-against-full-a13r). |
| ft-current (2,000-step fine-tune of run6b, 2026-10-21) | As run6b (the 45 books, `training-fonts`, BnL antiqua lines); fonts in `ft-current.ocrz.fonts.tsv` |
| ft-expanded (same fine-tune, expanded fonts) | As ft-current plus the font inventory selection (`--font-list`, 7,029 faces); fonts in `ft-expanded.ocrz.fonts.tsv` |
| run7 (from scratch, 2026-10-21) | Expanded font selection (as ft-expanded), the 117 Gutenberg books, BnL antiqua training lines; fonts in `run7.ocrz.fonts.tsv` |
| ftx-ctl (2,000-step continuation of ft-expanded, 2026-10-22) | As ft-expanded; fonts in `ftx-ctl.ocrz.fonts.tsv` |
| ftx-bnl35 (same continuation, BnL lines at real_fraction 0.35, 2026-10-22) | As ftx-ctl |
| ftx-pdf (private track; same continuation, 2026-10-22) | As ftx-ctl plus 50,472 born-digital PDF lines from SCS's private collection (overlap-gated); never shipped |
| 7-gram character language model (experimental) | The 45 Gutenberg books |
| Multilingual character language model and lexicon, including the browser's `o7m10q4l16.lm` (src/lm_file.zig, read by `ocrz --lm`) | Training split of the 117 Gutenberg books (45 plus the 72 multilingual ones), per tools/corpus_split.zig |

Font provenance per model: from 2026-10-21 the trainer writes `MODEL.fonts.tsv`
next to each model it saves (it covers MODEL and MODEL.best): one row per
distinct face it sampled from, with the file's sha256, face index, split
(train or held-out), category, copies (sampling weight) and family. A model's
row above names that file instead of listing fonts; the per-file details
(source, name-table fields, license class) are in the inventory manifest,
joined by sha256.

## Font inventory (2026-10-21)

`ocrz-font-inventory scan` reads each font's own tables (bounds-checked; no
font is trusted): sha256, every face of a collection, the `name` table
copyright (ID 0), manufacturer (8), designer (9), license (13) and license
URL (14), outline kind, variable/color/bitmap-only flags and charset
coverage. `tools/font_info.zig` classifies the license text: open (OFL,
Apache, UFL, GPL with font exception, GUST, MIT, Bitstream Vera, CC0/CC-BY,
public domain; dual licenses count as their permissive option), share-alike,
unclear (terms that do not address training: used), or forbids training (a
training or machine-learning term in the same sentence as a prohibition:
excluded and logged). The manifest itself lists file paths, so it stays in the
gitignored cache (`corpus/cache/fonts/manifest.tsv`); these are its counts.

Distinct faces (sha256 plus face index; 6,119 distinct files, 6,604 faces),
by the first source a file was found under:

| Source | Faces | Open | Unclear |
|---|---|---|---|
| nixpkgs `google-fonts` (Linux) | 3,839 | 3,777 | 62 |
| other nixpkgs font packages installed on Linux (Noto, corefonts, Powerline, Nerd Fonts, TeX Gyre, ...) | 723 | 547 | 176 |
| `training-fonts` flake package fonts not installed system-wide | 1,202 | 1,201 | 0 (1 unreadable) |
| Linux user fonts | 1 | 1 | 0 |
| macOS `/System/Library/Fonts` | 307 | 58 | 249 |
| macOS `/System/Library/Fonts/Supplemental` | 476 | 130 | 346 |
| macOS downloaded font assets (`AssetsV2`) | 24 | 0 | 24 |
| macOS user-installed fonts | 32 | 8 | 24 |

No face forbids training. The only training-term hit in any name table is the
font name "Train One". Full license documents shipped beside the fonts were
searched as well (2,020 license files in the google/fonts source, 23 in other
package directories): the SIL OFL FAQ (1.25, 1.26) says a font produced by an
AI system trained on OFL fonts is a derivative font and must stay under the
OFL, and that using OFL fonts in AI tools whose output is not a font is normal
use; neither forbids training a recognizer. The macOS software license grants
use of its fonts "to display and print content while running the Apple
Software" and does not mention training, so macOS fonts are "unclear" and used
per SCS's decision. Microsoft's core fonts carry Monotype copyright lines and
no training terms.

Selection (`tools/select-fonts`, then `tools/instance-fonts`, then a render
probe of every face in its own process): faces that cover basic Latin letters,
digits and punctuation with glyf or CFF outlines, excluding color (40),
symbol-encoded (5), unicase (7), small-caps and initials (209), icon, symbol,
barcode and redaction (21), no basic Latin (644) and unreadable or
unrenderable (33). stb_truetype has no `fvar`/`gvar`/`CFF2` support and draws
only a variable font's default instance, so `hb-subset --instance` pins the
named instances nearest weights 300 and 700 of each selected variable face as
static fonts (1,386 instances). The render probe rejected none; the trainer's
load-time check (sha256, table directory, stb parse, basic Latin, a rendered
test string) rejected 2 more.

| | Faces | Families (typographic family name) |
|---|---|---|
| `training-fonts` (run6b: 1,109 train + 161 held out) | 1,270 | 87 |
| Selection, including the 1,386 weight instances | 7,029 | 2,145 (2,060 new, 85 already in `training-fonts`) |

Selected faces by category (Google Fonts METADATA.pb category where known,
else OS/2 class bytes and family-name patterns): text 5,232, display 672,
handwriting 508, monospace 605, blackletter 12. Two families in
`training-fonts` would fail the selection (EB Garamond SC, small capitals;
Linux Biolinum Keyboard O, key-cap symbols), so run6b and earlier trained on
them.

GT4HistOCR overlap check (2026-10-30): no GT4HistOCR book is one of the 69
OCR-D gt_structure_text works of the sealed historical holdout (work names
from the upstream tree at commit 379f597, not from the holdout pages), of
the CREMMA Latin works (Alciati 1581, Aneau 1564, Vigiliae Rhetorum 1681,
Zoologia Danica 1779, More 1520, Historia de duobus amantibus), or of the
VD-SBB tuning works; GT4HistOCR has no French. Two holdout authors also
have a different, later book in dta19 (Clauren, Liebe 1827; Vischer, Auch
einer 1879); tools/prepare-gt4histocr leaves both books out.

## Evaluation only (never trained on)

| Source | License | Use |
|---|---|---|
| BnL antiqua test and validation residues (lines 1 and 10 mod 19) | CC0-1.0 | Test and tuning sets; the validation lines inverted (light on dark) are the polarity test set, inv (2026-11-04) |
| SCS's private scans (corpus/private, never committed) | Private | Valid-word comparison against Tesseract |
| Tesseract 5.5.3 with tessdata_best eng, deu, fra, spa, lat, deu_latf and the Fraktur and Latin script models | Apache-2.0 | Reference engine |
| Noisy OCR Dataset (NOD), Old Books: clean color and bilevel pages with ground truth (zenodo.org/records/5068735) | CC-BY-4.0 (attribution if results or data are published) | Out-of-source page-level test set |
| NOD Old Books noise variants 03, 04, 06, 07, 08 (color) and 09, 10, 11 (bilevel): the same 322 pages with blur, weak ink, watermarks, scribbles, ink stains and salt-and-pepper noise (zenodo.org/records/5068735) | CC-BY-4.0 | Robustness test set |
| IMPACT-BHL ground truth (2,165 pages of six natural-history books, 1708-1913, English, French, German, Latin; images from the Biodiversity Heritage Library; FineBooks copy at huggingface.co/datasets/finebooks/bhl-impact-gt) | CC-BY 3.0 (attribute IMPACT and BHL) | Page test set |
| Tapuscorpus (HTR-United; 154 pages of French typewritten documents 1896-1984 from Gallica, the Archives nationales, BLJD and Europeana; github.com/HTR-United/tapuscorpus) | CC-BY 4.0 | Line test set (typewritten and printed lines from the ALTO boxes) |
| UNLV-ISRI OCR test data, 3B sets bus, doe3, mag, news (1,385 English pages: business letters, typewritten DOE reports, magazines, newspapers; sourceforge.net/projects/isri-ocr-evaluation-tools-alt) | Apache 2.0 (Google Code archive project metadata) | Page test set, read zone by zone as Tesseract's UNLV tests do |
| UNLV-ISRI OCR test data, 3B sets legal, rep, spn, doe2 (1,204 pages: legal documents, reports, Spanish, typewritten DOE reports; same source) | Apache 2.0 (as above) | Sealed holdout, scored only with tools/holdout-score (docs/plan_context/holdout.md); never inspected |
| OCR-D gt_structure_text (217 pages from 69 Deutsches Textarchiv works, 1500-1900, Fraktur, Schwabacher and antiqua; German, Latin, English, French, Hebrew; PAGE-XML; github.com/OCR-D/gt_structure_text, commit 379f597) | CC-BY-SA-4.0 (LICENSE.md; ShareAlike: per-page scores are not published as data) | Sealed historical-print holdout (tools/holdout-score --suite pages) |
| Gallicorpora HTR-imprime-16e-siecle, -17e-siecle, -18e-siecle (French early-modern antiqua print from Gallica, ALTO; github.com/Gallicorpora, commits 3befa3d, e03cc1b, f22104f) | CC0-1.0 (LICENSE in each repository; the HTR-United catalog says CC-BY, the repository file is taken) | Sealed historical-print holdout |
| CREMMA Early Modern Books (98 pages, 1500-1779, Middle French and Latin, some binarized; ALTO; github.com/HTR-United/cremma-16-17-print, commit 72df865) | CC0-1.0 (LICENSE) | Sealed historical-print holdout |
| OCR-D-GT-VD-SBB (348 pages from 67 German-language prints of the 16th-18th centuries, mostly Fraktur, digitized by the Berlin State Library; PAGE-XML; github.com/OCR-D/OCR-D-GT-VD-SBB, commit 481f723) | CC-BY-4.0 per README, CC-BY-SA-4.0 per LICENSE file (both allow local evaluation) | Historical tuning pages (corpus/cache/hist-tuning, never the holdout) |
| FONDUE-FR-PRINT-16 (930 pages of 16th-century French print from Gallica; ALTO; github.com/FoNDUE-HTR/FONDUE-FR-PRINT-16, commit cf5f059) | CC-BY 4.0; images belong to Gallica | Historical tuning pages (200-page sample) |
| OCR17plus (17th-century French print from Gallica; PAGE-XML; github.com/e-ditiones/OCR17plus, commit 9263290) | CC-BY data, images from Gallica under its terms | Historical tuning pages (200-page sample) |
| SETAF HTR-SETAF-Pierre-de-Vingle and SETAF-autres-romain (16th-century French print, gothic and roman type; ALTO; github.com/SETAFDH, commits ac6b5fc, 08d15a6) | CC-BY 4.0 | Historical tuning pages (150-page samples) |
| Apple Vision (macOS 26 Vision framework, run on SCS's Mac) | Apple software license; used only to produce comparison readings | Reference engine |
