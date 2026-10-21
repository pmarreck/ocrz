# Training sources

Every input that shapes a trained model (recognizer weights, language models,
label priors) is listed here before it is used, with its license and the
duties it brings. The repository is private and all rights reserved
(2026-10-21), and the models may be sold, so share-alike, non-commercial and
no-training terms matter; a source with any of them needs BDFN's approval and a
note here. Evaluation-only data (never trained on) is listed at the end.

Whether a trained model is a derivative of its training data is legally
unsettled; the ledger exists so that what any model saw can be answered later.

## Sources

| Source | What it supplies | License | Duties | Used by |
|---|---|---|---|---|
| Fonts in the `training-fonts` flake package (35 nixpkgs packages, pinned by flake.lock): Liberation, DejaVu, EB Garamond, Courier Prime, Linux Libertine, Crimson, Source Serif/Sans/Code Pro, IBM Plex, Roboto, Roboto Slab, Open Sans, Lato, Merriweather, Fira, Fira Code, Inconsolata, Cantarell, Junicode, CM Unicode, Alegreya, Alegreya Sans, Vollkorn, Overpass, Montserrat, Raleway, Old Standard, Libre Baskerville, Libre Caslon, Libre Bodoni, Cormorant, Gentium, Andika, Anonymous Pro | Glyph shapes for synthetic lines | OFL-1.1, except Roboto Slab and Open Sans (Apache-2.0) and DejaVu (Bitstream Vera, "free" in nixpkgs) | None for rendered images; the fonts themselves are not shipped | All recognizer models |
| UnifrakturMaguntia, UnifrakturCook (Google Fonts) | Fraktur glyphs | OFL-1.1 | As above | Run 4 and later |
| Project Gutenberg books in `tools/text_corpus.manifest`: 45 mostly English books | Text of synthetic lines; character language model; label priors | US public domain | Strip Gutenberg headers and the trademark name (src/synth/text.zig does); public domain status outside the US is not guaranteed by Gutenberg | All models so far |
| Project Gutenberg, 72 books added 2026-10-21 (12 each German, French, Dutch, Spanish, Italian, Portuguese; commit 042bcf6) | As above, multilingual | US public domain | As above | Models started after commit 042bcf6 (2026-10-21 09:33) |
| BnL ground truth newspapers before 1878, antiqua lines outside the test and validation residues (17,252 lines; `tools/prepare-bnl-eval SPLIT=train`) | Real scanned training lines | CC0-1.0 | None | Run 6b and later |
| Reader marks generated with OpenAI GPT Image 2.5 Flare (`gpt-image-2.5-flare-2026-09-08`) on transparent backgrounds, first batch of 24 on 2026-10-21; prompts and per-image metadata kept with the images outside the repository | Highlighter, pen and pencil marks and short handwritten notes laid over synthetic pages | OpenAI API terms; they are understood to assign outputs to the API customer, not yet verified against the current text | Generated images are not committed; each batch is vetted by BDFN before use; handwritten text in a mark is a label only after vetting | None yet |

## Models

| Model | Sources |
|---|---|
| run1 to run5, ablations, architecture comparisons, polarity fine-tunes | Fonts (Fraktur fonts from run 4 on), the 45 Gutenberg books |
| run6a | Fonts with Fraktur, the 45 Gutenberg books (corpus loaded before the multilingual books arrived) |
| run6b | As run6a, plus BnL antiqua training lines |
| 7-gram character language model (experimental) | The 45 Gutenberg books |
| Multilingual character language model and lexicon, and its compact files (tools/lm_file.zig; candidate to ship with the reader) | The 117 Gutenberg books (45 plus the 72 multilingual ones); training books only, per tools/corpus_split.zig |

## Evaluation only (never trained on)

| Source | License | Use |
|---|---|---|
| BnL antiqua test and validation residues (lines 1 and 10 mod 19) | CC0-1.0 | Test and tuning sets |
| BDFN's private scans (corpus/private, never committed) | Private | Valid-word comparison against Tesseract |
| Tesseract 5.5.3 with tessdata_best eng, deu, fra | Apache-2.0 | Reference engine |
| Noisy OCR Dataset (NOD), Old Books: clean color and bilevel pages with ground truth (zenodo.org/records/5068735) | CC-BY-4.0 (attribution if results or data are published) | Out-of-source page-level test set |
| Apple Vision (macOS 26 Vision framework, run on BDFN's Mac) | Apple software license; used only to produce comparison readings | Reference engine |
