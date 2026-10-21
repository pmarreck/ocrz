# Corpus, font and benchmark sources

Research snapshot taken 2026-10-20 by web lookup only; nothing was downloaded.
License text is quoted from the source page where we could reach it. Where we
could only reach a secondary source (a mirror, a survey or a search snippet),
the entry says so and should be re-checked against the primary page before
the data enters the pipeline. This is a research note, not legal advice.

Each dataset entry answers three questions in the notes column:

- **CI-eval**: may a public repository's CI fetch the data from its official
  host and score against it, without the repository redistributing it?
- **MIT weights**: may we train on it and publish the resulting weights under MIT?
- **Samples**: may we commit a few pages or lines to this repository?

"Share-alike" (CC BY-SA, GFDL) and "non-commercial" (CC BY-NC, research-only)
are the two recurring traps. Whether trained weights are a derivative work of
their training data is legally unsettled. Treat share-alike training data as a
risk to the MIT license on weights, and non-commercial data as unusable for
training.

## 1. Fonts for synthetic rendering

The google/fonts repository groups families by license in top-level
directories. Counts below come from the GitHub tree API on 2026-10-20
(subdirectories per license directory). The repository's `cc-by-sa/` directory
holds documentation, not fonts.

| Name | URL | License (quoted) | Contents | Approx. size | Suitability | Notes |
|---|---|---|---|---|---|---|
| Google Fonts, `ofl/` | https://github.com/google/fonts | "Most of the fonts in the collection use the SIL Open Font License, v1.1." (OFL-1.1) | Families of every style; includes period faces listed below | 2,015 families | Training | OFL allows rendering images and shipping a model trained on those images. Some families carry a Reserved Font Name, which only matters if we redistribute modified fonts. Bundling unmodified fonts is allowed if each ships with its license. |
| Google Fonts, `apache/` | same | "Some fonts use the Apache 2 license." (Apache-2.0) | Mostly display and handwriting-style faces; includes Special Elite (typewriter), Roboto Slab, Permanent Marker, Homemade Apple, the jsMath Computer Modern cuts | 44 families | Training | Handwriting-style faces (Homemade Apple, Rock Salt, Schoolbell and others) are a cheap, weak proxy for handwriting. |
| Google Fonts, `ufl/` | same | "The Ubuntu fonts use the Ubuntu Font License v1.0." (Ubuntu-font-1.0) | Ubuntu, Ubuntu Mono, Ubuntu Sans and condensed variants | 5 families | Training | UFL is permissive for rendering; derivatives of the font itself must be renamed. |
| Noto | https://github.com/notofonts/notofonts.github.io | "All Noto fonts (in the `fonts/` directory) are licensed under the SIL Open Font License." (OFL-1.1) | Per-script families aimed at full Unicode script coverage | "150+ repos" (script repositories); total family count not stated on the page | Training | CJK lives in the separate `noto-cjk` repository and emoji in `googlefonts/noto-emoji`. Noto is the default for non-Latin scripts but is a single design per script, so pair it with other faces to avoid overfitting one design. |
| Liberation | https://github.com/liberationfonts/liberation-fonts | "This Font Software is licensed under the SIL Open Font License, Version 1.1." (OFL-1.1) | Sans, Serif, Mono, metric-compatible with Arial, Times New Roman, Courier New | 3 families | Training | Metric compatibility with the three most common office fonts makes these the closest legal stand-ins for real business documents. |
| DejaVu | https://dejavu-fonts.github.io/License.html | "Bitstream Vera Fonts Copyright" plus "Arev Fonts Copyright" (SPDX: Bitstream-Vera, Arev) | Sans, Serif, Mono with wide Latin, Greek, Cyrillic, Armenian, Georgian coverage | ~3 families with many weights | Training | Permissive; derivatives must be renamed. |
| TeX Gyre | https://www.gust.org.pl/projects/e-foundry/tex-gyre | "released under the GUST Font License (GFL)", stated as "legally equivalent to the LaTeX Project Public License (LPPL), version 1.3c or later" | Adventor (Avant Garde), Bonum (Bookman), Chorus (Zapf Chancery), Cursor (Courier), Heros (Helvetica), Pagella (Palatino), Schola (Century Schoolbook), Termes (Times) | 8 families | Training | Classic book and office faces. LPPL obligations apply to redistributing modified fonts, not to rendered images. |
| URW base35 | https://github.com/ArtifexSoftware/urw-base35-fonts | "distributed under the GNU AFFERO GENERAL PUBLIC LICENSE Version 3 ... with the following exemption: ... permission is granted to include these font programs in a Postscript or PDF file" (AGPL-3.0 with font exception) | Ghostscript's substitutes for the 35 PostScript Level 2 fonts (Nimbus Roman/Sans/Mono, URW Bookman, Palladio, etc.) | 35 fonts | Training, with care | Rendering pixels with an AGPL font is very unlikely to bind our weights, but never vendor these files into the MIT repo. TeX Gyre covers the same designs under a looser license, so prefer it. |

Period, typewriter and newspaper-like faces available under OFL in `google/fonts/ofl/`
(directory names as they appear there): `imfell*` (IM Fell, 10 cuts reproducing
17th-century English types), `oldstandardtt` (19th-century "Modern" book face),
`ebgaramond`, `cormorant*`, `librecaslontext`, `librebaskerville`, `librebodoni`,
`crimsontext`, `crimsonpro`, `ptserif`, `sourceserif4`, `newsreader` (designed
for news text), `playfairdisplay`, `abrilfatface` (headline display),
`spectral`, `courierprime`, `cutive` and `cutivemono` (typewriter),
`xanhmono`, `unifrakturmaguntia` and `unifrakturcook` (blackletter/Fraktur),
`pirataone`, `gothica1`. Special Elite (typewriter) is in `apache/`. IM Fell's
designer site historically carried a different, more restrictive license;
use only the Google Fonts copy, which is OFL.

No permissive font reproduces a degraded hot-metal or Linotype newspaper face
exactly. Newsprint realism has to come from augmentation (ink spread, show-through,
halftone, low dpi) on top of these designs.

## 2. Text corpora for rendering

| Name | URL | License (quoted) | Contents | Approx. size | Suitability | Notes |
|---|---|---|---|---|---|---|
| Project Gutenberg | https://www.gutenberg.org/policy/license.html | Works are "in the public domain in the United States"; the trademark license applies only if the name is kept: "You may still distribute the ebooks if you strip the Project Gutenberg license and all references to Project Gutenberg." | Public-domain books, mostly English, plus French, German, Finnish, Dutch and others | ~75,000 eBooks (catalog count from memory, not re-verified today) | Training | Strip the PG header and footer before use and never ship text that says "Project Gutenberg". PG states "The Foundation makes no representations concerning the copyright status of any work in any country" outside the US. Bulk fetching must use mirrors per the robot-access policy. Clean, modern transcription, so it does not model OCR noise. |
| Wikipedia and Wikisource dumps | https://dumps.wikimedia.org/legal.html | "all original textual content is licensed under the GNU Free Documentation License" "and the Creative Commons Attribution-Share-Alike 4.0 License" (CC-BY-SA-4.0 / GFDL-1.3) | Encyclopedic text in ~300 languages; Wikisource adds transcribed source texts | Tens of GB compressed per large language | Training, with an attribution plan | Terms of Use section 7 allow attribution "Through hyperlink (where possible) or URL to the page or pages that you are reusing" or "Through a list of all authors." If weights are judged a derivative, share-alike conflicts with MIT. Safer pattern is rendering Wikipedia text only into images that are not published, plus a NOTICE file crediting Wikipedia contributors with dump date and URL. Wikisource transcriptions of public-domain works are probably not copyrightable in the US, but the site still labels them CC BY-SA. |
| Common Corpus (PleIAs) | https://huggingface.co/datasets/PleIAs/common_corpus | "All data in Common Corpus are either uncopyrighted or freely licensed." Per-document `license` field includes public domain, CC0, CC-By-SA, MIT, Open Parliament Licence v3.0 | Multilingual books, newspapers, government, code, science | 2,267,302,720,836 tokens; 33 languages over 1B tokens | Training, filtered | Filter to public-domain and CC0/CC-BY rows to avoid share-alike. Some rows contain raw OCR artifacts, so it doubles as a source of realistic OCR noise but must not be rendered as "clean" truth without filtering. |
| Tatoeba | https://tatoeba.org/en/downloads | "These files are released under CC BY 2.0 FR." "A part of our sentences are also available under CC0 1.0." | Short sentences in several hundred languages | Millions of sentences | Training | Use the CC0 subset for zero attribution burden. Good for rare-language coverage, poor for long-line layout. |
| Leipzig Corpora Collection | https://wortschatz.uni-leipzig.de/en/download | Unverified. The primary page was behind an anti-bot wall. A government mirror of the terms says downloads are CC BY, while the same mirror quotes "non-commercial personal and scientific purposes ... CC BY-NC". | Random sentences from news and web, 250+ languages, 10K to 1M sentences per corpus | Varies | Unusable until verified | Re-check https://wortschatz.uni-leipzig.de/en/usage by hand. Source sentences come from copyrighted news sites. |
| Tesseract langdata / langdata_lstm | https://github.com/tesseract-ocr/langdata_lstm | Apache-2.0 (repository license) | Training text, wordlists, unicharsets, per-language config | ~100+ language and script directories | Training with caution, evaluation never | Repository license is Apache-2.0, but text provenance is not documented. A 2018 third-party blog says it came from "a huge corpus of text coming from the web" (not confirmed by official docs). The README notes some languages were trained with commercial fonts. Using Tesseract's own training text also blurs the "independent of Tesseract" story. |
| Unicode CLDR exemplar characters | https://cldr.unicode.org | Unicode License v3 (from memory; not re-quoted today) | Per-locale required character sets | Small | Training (charset design) | Use to define which glyphs each language model must cover and to generate coverage-forcing synthetic lines. |

The Gutenberg books we use are listed with SHA-256 hashes in
`tools/text_corpus.manifest` and fetched by `tools/fetch-text-corpus`. Besides
the English set, the manifest holds about a dozen mostly 19th-century prose
books each in German, French, Dutch, Spanish, Italian and Portuguese, chosen
from the official catalog by language field. Gutenberg has no Luxembourgish
texts. Each added book has under 0.5% of its body characters outside the
recognizer alphabet.

Web-crawl corpora (OSCAR, CC-100, FineWeb and similar) are omitted on purpose.
Their wrappers carry permissive licenses, but the underlying pages are
copyrighted, which makes them a poor fit for MIT-published weights.

## 3. Real OCR evaluation sets with ground truth

| Name | URL | License (quoted) | Contents | Approx. size | Suitability | Notes |
|---|---|---|---|---|---|---|
| UNLV-ISRI OCR test data | https://sourceforge.net/projects/isri-ocr-evaluation-tools-alt/ ; original Google Code archive `isri-ocr-evaluation-tools` | SourceForge lists "Apache License V2.0" for the project. No statement found that this license explicitly covers the page images. | 1990s ISRI annual-test pages: business letters (`bus`), DOE reports (`doe3`), magazines (`mag`), newspapers (`news`), Spanish (`spn`), with zoned ground-truth text; Tesseract's `unlvtests` harness uses these | ~70 MB for `zset.4B.tar.gz`; several archives in total | Both (likely) | Best-known independent printed-English benchmark with published Tesseract history. CI-eval: yes, fetch from SourceForge or the Google Code archive. MIT weights: plausible under Apache-2.0, but keep it eval-only so the headline number stays clean. Samples: probably fine under Apache-2.0, but confirm first. Scoring tools: ocreval (Apache-2.0, https://github.com/eddieantonio/ocreval). |
| Noisy OCR Dataset (NOD), "Old Books" + "Yarmouk" | https://zenodo.org/record/5068735 | "Creative Commons Attribution 4.0 International" (CC-BY-4.0) | 322 English book page scans printed 1853 to 1920, and 100 Arabic pages, each in 44 versions (clean plus artificial blur, weak ink, salt-and-pepper, watermark, scribbles, ink stains), with ground truth | 27.6 GB; 14,168 English images | Both | Used by the Hegghammer 2022 Tesseract-vs-cloud benchmark, so a published comparison point exists. CI-eval: yes. MIT weights: yes with attribution. Samples: yes with attribution. Synthetic noise is generated by an R script, so noisy variants test robustness rather than real degradation. |
| GT4HistOCR | https://zenodo.org/record/1344132 | "Creative Commons Attribution 4.0 International" (CC-BY-4.0) | Line images with diplomatic transcriptions, German Fraktur and Early Modern Latin, 15th to 19th century | 313,173 lines; 4.0 GB | Both | Subcorpora follow different transcription guidelines; authors advise per-subcorpus models. CI-eval, MIT weights, samples: yes with attribution. |
| BnL ground truth newspapers before 1878 | https://huggingface.co/datasets/biglam/bnl_ground_truth_newspapers_before_1878 | `cc0-1.0` (CC0-1.0) | Hand-corrected, double-keyed line transcriptions from Luxembourg newspapers in German, French, Luxembourgish; antiqua (19,282) and fraktur (14,025) lines | 33,307 lines; ~4 GB | Both | Lines only, no page layout. CI-eval, MIT weights, samples: yes, no conditions. Good first historical-newspaper set. |
| OCR-D ground truth | https://ocr-d.de/en/data ; e.g. `gt_structure_text` | Mixed. The OCR-D data page (via search snippet) says data is "subject to CC-BY-SA", and image data may carry other licenses. Some repositories are CC-BY-4.0; `gt_structure_1_1` and `tboenig/17_frak_complex` are CC0-1.0. | Pages 1500 to 1900, PAGE-XML with layout and text, mostly German | Varies by repository | Evaluation for CC-BY-SA repos; both for CC0/CC-BY repos | Check each repository's LICENSE file. CI-eval: yes. MIT weights: avoid the CC-BY-SA ones. tesstrain's bundled `ocrd-testset.zip` is Deutsches Textarchiv data marked public domain. |
| IMPACT dataset | https://www.digitisation.eu ; https://primaresearch.org/datasets/IMPACT_Digitisation | Per search snippet: "mainly distributed under attribution, non-commercial, share alike licence, but please check every dataset". KB (Netherlands) subset reported as public domain. | ~600,000 images, ~45,000 pages with PAGE ground truth from European libraries, many languages | Large | Evaluation (most); both (KB subset) | Registration on primaresearch.org. CI-eval: only if the fetch needs no personal login, which is doubtful. MIT weights: no for the BY-NC-SA bulk. Samples: no. |
| ENP (Europeana Newspapers) ground truth | https://primaresearch.org/datasets/ENP | No explicit license found; the ICDAR 2015 paper says libraries contributed content "free of any legal restrictions" | 500+ historical newspaper pages from 12 libraries, PAGE-XML with full text, regions, reading order | 500+ pages | Evaluation, pending license | Registration-gated on PRImA. Treat as eval-only until a license is found. |
| BLN600 | https://orda.shef.ac.uk/articles/dataset/BLN600_A_Parallel_Corpus_of_Machine_Human_Transcribed_Nineteenth_Century_Newspaper_Texts/25439023 | Main dataset license not confirmed (page returned 403). Companion image patches are CC-BY-NC-ND-4.0. Archive is password-protected to deter "automated scraping for AI training". | 600 British Library 19th-century newspaper images, human transcriptions, Gale OCR | 600 pages | Evaluation at most | MIT weights: no; the authors explicitly oppose training use. CI-eval: password and probable NC terms make it a manual, local-only eval. |
| Chronicling America (Library of Congress) | https://www.loc.gov/collections/chronicling-america/about-this-collection/rights-and-access/ | LoC says the newspapers are in the public domain or have no known copyright restrictions; responsibility for legal assessment "ultimately rests with persons desiring to use the item" (from search snippets; page returned 403) | ~20M US newspaper page scans with machine OCR | Very large | Training images and unsupervised text; never ground truth | The OCR text is machine output, not ground truth. Scoring against it would measure agreement with old OCR. Useful for real degraded-newsprint images in self-training or for hand-transcribing our own eval pages. |
| American Stories | https://huggingface.co/datasets/dell-research-harvard/AmericanStories | CC-BY-4.0 ("has a CC-BY 4.0 license") | Article-level text re-OCR'd from Chronicling America scans with a deep-learning pipeline | 340 GB | Training text only | Described as "silver quality", with no human-verified subset listed. Not ground truth. |
| Wikisource ProofreadPage (validated pages) | https://wikisource.org | Text CC-BY-SA-4.0 per Wikimedia terms; scans usually public domain | Page scans paired with human-proofread text; "validated" means a second proofreader approved it. Community portal reports 776,954 validated pages (English Wikisource). | ~0.8M validated English pages | Evaluation; training risky (share-alike) | No packaged dataset exists. We would need to build one from the API. Transcriptions follow Wikisource conventions (hyphenation joined, templates, some normalization), so the scoring needs a normalization layer. CI-eval: yes. Samples: yes with CC-BY-SA attribution. |
| FUNSD | https://guillaumejaume.github.io/FUNSD/work/ | "Use of the FUNSD Dataset is solely for non-commercial, research and educational purposes." | 199 noisy scanned forms, 31,485 words, entity labels | 199 pages | Evaluation only (and only arguably) | MIT weights: no. Samples: no. CI-eval: research-use eval in a public MIT project is a gray area; keep it local. |
| CORD | https://github.com/clovaai/cord | CC-BY-4.0 ("Creative Commons Attribution 4.0 International License") | Indonesian receipts with word boxes and text | 1,000 receipts released (800/100/100) | Both | Photographed receipts; good for the "photographed pages" stage. |
| HierText | https://github.com/google-research-datasets/hiertext | "The HierText dataset are released under CC BY SA 4.0 license." | Scene and document images from Open Images with word, line, paragraph annotations | 11,639 images; ~1.2M words | Evaluation; training risky (share-alike) | ocrs trains on it. For us, the share-alike term creates the same weights risk as Wikipedia. |
| DocBank | https://github.com/doc-analysis/DocBank | Repository says "We update the license to Apache-2.0", plus "Please DO NOT re-distribute our data." | arXiv pages with weakly supervised token-level labels | 500K pages | Evaluation of layout; training plausible | The no-redistribution request conflicts with the stated license; do not commit samples. Text comes from LaTeX sources, so it is independent of any OCR engine. |
| DIBCO / H-DIBCO (binarization) | https://vc.ee.duth.gr/dibco2019/ | No license or terms found on the competition page | Degraded historical images with pixel-level binarization ground truth | ~86 images for 2009 to 2016, plus yearly additions | Evaluation (binarization only), pending license | Useful only if ocrz exposes a binarization stage. No text ground truth. |
| IAM Handwriting Database | https://fki.tic.heia-fr.ch/databases/iam-handwriting-database | Per search snippet: "freely available for non-commercial research purposes"; registration requested | Modern English handwriting, forms/lines/words | ~1,500 forms (from memory) | Evaluation only, local | MIT weights: no. Samples: no. CI-eval: registration-gated, so local only. The site's TLS certificate had expired when fetched. |
| RIMES (complete) | https://zenodo.org/records/10812725 | "Creative Commons Attribution Non Commercial 4.0 International" (CC-BY-NC-4.0) | French handwritten letters (fictitious, no PII) | 14.8 GB; 12,723 pages | Evaluation only | MIT weights: no. CI-eval: Zenodo fetch is easy and non-commercial eval is plausibly fine. Samples: no. |
| Bentham Dataset R0 | https://zenodo.org/records/44519 | "Creative Commons Attribution 4.0 International" (CC-BY-4.0) | Jeremy Bentham manuscripts (tranScriptorium), 18th/19th-century English handwriting | 3.5 GB | Both | The cleanest-licensed English handwriting set found. |
| ICDAR 2019 cBAD (READ) | https://zenodo.org/record/3568023 | "Creative Commons Attribution 4.0 International" (CC-BY-4.0) | 3,021 archival page images with text-line baselines | 4.7 GB | Both (line detection) | Baselines only, no transcriptions. Good for training and testing a line finder on historical pages. |
| ICDAR 2017 POD | https://www.icst.pku.edu.cn/cpdp/sjzy/ | Per search snippet: "a public database that is freely usable for research purposes" | CiteSeer scientific pages with figure, table, formula boxes | ~2,000 to 2,417 pages (sources disagree) | Evaluation only | No formal license; research-only wording. |
| PubLayNet | https://github.com/ibm-aur-nlp/PubLayNet | Annotations: "Community Data License Agreement – Permissive – Version 1.0". Images: "Use of the images must abide by the PMC Open Access Subset Terms of Use." | Auto-labeled layout (text, title, list, table, figure) for PubMed Central pages | ~360K pages (from memory) | Both (layout) | Images come from the PMC "commercial use collection", so per-article licenses are mostly CC-BY or CC0. Labels are auto-generated, not human. |
| DocLayNet | https://github.com/DS4SD/DocLayNet | "Community Data License Agreement – Permissive – Version 1.0" (CDLA-Permissive-1.0) | Human-annotated layout, 11 classes, finance, science, patents, tenders, law, manuals | 80,863 pages; 28 GiB core | Both (layout) | CDLA-Permissive places no restriction on "Results" such as trained weights. Best layout set for licensing and diversity. |
| OmniDocBench | https://github.com/opendatalab/OmniDocBench | "The dataset is for research purposes only and not for commercial use." | 1,651 PDF pages across 10 document types, English and Chinese, full-page parsing ground truth | 1,651 pages | Evaluation only, local | Reports Tesseract and PaddleOCR text-OCR scores (see section 4). MIT weights: no. |
| olmOCR-bench | https://huggingface.co/datasets/allenai/olmOCR-bench | "This dataset is licensed under ODC-BY-1.0." | 1,403 PDFs and 7,010 unit tests (text presence, absence, reading order, tables, math), including an "old scans" split | 357 MB | Evaluation | Unit-test style rather than CER. ODC-BY makes CI use and sample commits easy with attribution. |
| PRImA Layout Analysis Dataset | https://www.primaresearch.org/datasets/Layout_Analysis | Registration terms cover "personal, research and academic use"; other uses need contact | Magazine and technical page layouts, PAGE-XML | ~300+ pages (from memory) | Evaluation only, local | Registration-gated; no CI. |

## 4. Published benchmark numbers

Only numbers we actually located are listed. None of these is the ISRI or NOD
printed-English setting we care about, and engine versions are often missing,
so treat all of them as context rather than targets.

| Source | Benchmark | Numbers found | Caveats |
|---|---|---|---|
| "When Low CER is Not Enough", arXiv 2607.24077 (https://arxiv.org/html/2607.24077), Table 1 | Berrutti dataset: 175 public pages of historical Uruguayan documents | CER mean/median: docTR 10.23% / 5.74%, PP-OCRv5 10.87% / 8.18%, Tesseract 20.92% / 11.86%, EasyOCR 25.41% / 20.70%. WER mean/median: docTR 31.43% / 25.15%, PP-OCRv5 27.33% / 22.42%, Tesseract 41.21% / 29.63%, EasyOCR 59.47% / 62.28%. | Spanish typewritten/historical pages. Tesseract version and language model not stated. Large VLMs also listed. |
| "Confidence-Aware Document OCR Error Detection", arXiv 2409.04117 (https://arxiv.org/html/2409.04117), Table 2 | CORD / SROIE / FUNSD / private set | CER: docTR 3.2 / 4.0 / 7.7 / 5.4; PaddleOCR 4.3 / 5.3 / 8.9 / 4.5; EasyOCR 17.4 / 12.0 / 21.9 / 28.9 | Tesseract not evaluated. Units not stated (likely %). Versions not stated. |
| OmniDocBench README (https://github.com/opendatalab/OmniDocBench) | OmniDocBench v1.0 text-OCR subset | PaddleOCR vs Tesseract: English 0.071 vs 0.096; Chinese 0.055 vs 0.551; mixed 0.118 vs 0.250 | Metric not named in the extract; likely normalized edit distance (lower is better). Our extraction of the remaining attribute columns looked garbled, so only these three are reported. |
| Hegghammer 2022, J. Computational Social Science 5:861-882, doi:10.1007/s42001-021-00149-1 | NOD (322 English book pages, 100 Arabic, 43 noise variants) | Qualitative finding only: Textract and Document AI "performed substantially better than Tesseract, especially on noisy documents." | We did not retrieve the per-condition tables (paywall redirect). Compares cloud services, not small engines. Full text is on Oxford ORA. |
| docTR documentation (https://mindee.github.io/doctr/latest/using_doctr/using_models.html) | FUNSD and CORD end-to-end | db_resnet50 + crnn_vgg16_bn: FUNSD recall/precision 73.37 / 76.11; CORD 84.80 / 79.09. Azure Form Recognizer v3.2: 79.42 / 85.89 and 89.62 / 88.93. | No Tesseract row. Vendor self-report. |
| Tesseract 4.0 accuracy page (https://github.com/tesseract-ocr/tessdoc/blob/main/tess4/4.0-Accuracy-and-Performance.md) | Internal Google test, language uncertain ("Hindi?") | Total char errors: Tess 3.04 13.9, LSTM 7.6 | Tesseract-only, internal data, old. |
| imagetotable.ai blog (https://imagetotable.ai/references/tesseract-vs-paddleocr-receipt-benchmark) | SROIE, 361 receipts | CER: PaddleOCR 0.2045, Tesseract 0.3347 (Tesseract 5.3.4 vs PaddleOCR 3.7.0); a companion page lists docTR 19.7%, EasyOCR 28.3% | Vendor blog, not peer-reviewed. Low confidence. |

ocrs (https://github.com/robertknight/ocrs, Apache-2.0 or MIT; models trained on
HierText per ocrs-models) publishes no accuracy numbers and calls itself an
early preview. We found no published shared-benchmark number for ocrs against
Tesseract. We also found no peer-reviewed Tesseract 5.x CER on the ISRI/UNLV
set; producing that baseline ourselves with Tesseract 5.5.3 is the first job.

## Recommended first picks

**Training text and fonts.**
1. google/fonts `ofl/` + `apache/` + `ufl/`, plus Noto for non-Latin scripts, plus Liberation and TeX Gyre for office and book faces. All allow rendering and MIT weights.
2. Project Gutenberg with headers stripped, for English and other Western European prose.
3. Common Corpus filtered to public-domain/CC0 rows, for multilingual text. Tatoeba CC0 fills in rare languages.

**Printed-English evaluation with independent ground truth.**
1. UNLV-ISRI test data (bus, doe3, mag, news) scored with ocreval. It is the historical Tesseract yardstick.
2. NOD "Old Books" (CC-BY-4.0), which also has a published Tesseract comparison.
3. A frozen, hand-checked sample of Wikisource validated pages as a third, larger set, scored with a normalization layer.

**Layout evaluation.**
1. DocLayNet (CDLA-Permissive-1.0), human-labeled.
2. PubLayNet (CDLA-Permissive annotations, PMC OA images) for scale.
3. ICDAR 2019 cBAD (CC-BY-4.0) for text-line detection on historical pages.

**Traps to avoid.** Share-alike data (Wikipedia, Wikisource text, HierText,
most OCR-D) as training input for MIT weights. Non-commercial or research-only
data (IAM, RIMES, FUNSD, OmniDocBench, IMPACT bulk, BLN600, ICDAR POD, PRImA)
anywhere except local evaluation. Chronicling America and American Stories text
treated as ground truth. Tesseract's langdata text, which has undocumented
provenance. URW base35 fonts committed to the repository.
