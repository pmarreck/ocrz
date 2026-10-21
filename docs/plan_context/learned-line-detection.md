# Learned text-line detection: research notes (2026-10-21)

Question: should ocrz replace or complement its hand-written line finder
(`src/layout.zig`: Sauvola binarization in both polarities, rule and
large-component erasure, recursive XY-cut, row-projection bands with valley
cuts) with a small convolutional text-line detector trained on synthetic pages?

Short answer: complement first, then replace piece by piece where it measurably
wins. Keep XY-cut for reading order (run on predicted line boxes instead of
pixels) and keep the current finder as the reference and fallback until the
learned detector beats it on the 145-page valid-word comparison.

Figures marked (unverified) come from memory of the papers' bodies or from
repository defaults and were not rechecked for this note.

## 1. Existing small detectors

| Model | Output | Size | Input / speed reported |
|---|---|---|---|
| DBNet [1] | probability map + learned threshold map; boxes from shrunk text kernels, dilated back | ResNet-18 backbone (paper's light variant) | 62 FPS on MSRA-TD500 (GPU), F 82.8 |
| PP-OCR detector [2] | DB on MobileNetV3-large x0.5 | 1.4 MB after pruning (2.6 MB unpruned) | unpruned 2.6 MB: 173 ms on a Xeon Gold 6148; pruned: 133 ms on Snapdragon 855. Inference resizes the long side to 960 px by default (unverified) |
| PP-OCRv3 / v4 detector [3][4] | DB with LK-PAN, RSE-FPN, distillation | v4 mobile: 4.7 MB | no official CPU time found |
| docTR [5] | DB or LinkNet or FAST word-level boxes | db_mobilenet_v3_large 4.2 M params; linknet_resnet18 11.5 M | 1024x1024 input; 0.5 s per image on an i7-11800H (CPU, batch 1) |
| PAN [6] | text-kernel segmentation + per-pixel similarity vectors, grouped by Pixel Aggregation | ResNet-18 (unverified) | 84.2 FPS on CTW1500 (GPU), F 79.9 |
| EAST [7] | per-pixel score + rotated box or quadrilateral geometry | PVANet / VGG (unverified) | 13.2 FPS at 720p (GPU) |
| CRAFT [8] | character region score + inter-character affinity score | VGG-16-BN (unverified) | not reported in abstract |
| dhSegment [9] | generic pixel-wise CNN with task-specific post-processing; used for baselines, pages, illustrations | ResNet-50 encoder (unverified) | n/a |
| ARU-Net [10] | baseline / separator / other pixel classes, clustered into baselines | not stated in abstract | cBAD 2017 complex track F 0.859 to 0.922; trainable from scratch on fewer than 50 annotated images with augmentation |
| Kraken BLLA [11][12] | heatmap of the band between baseline and mean line, plus region classes; skeletonized and vectorized to baselines, line polygons and region boundaries | modified U-Net on a ResNet-34 [12] | pages scaled to a fixed height, 1800 px (unverified) |

Scene-text detectors (DBNet, PAN, EAST, CRAFT, docTR) emit words or short text
instances and need a separate grouping step to form lines. The document-page
systems (Kraken, ARU-Net, dhSegment) predict lines directly. All of them are
fully convolutional encoder-decoders with cheap post-processing, which fits
ocrz's training stack. Even the smallest published detectors (1.4-4.7 MB) are
larger than ocrz needs for printed pages.

## 2. Output representation for a line recognizer

ocrz's recognizer wants one tight crop per line, in reading order, and its
recipe ablations showed tight crops matter (v1 vs v3 in
`real-scan-accuracy.md`). Options:

- Word boxes (docTR, PP-OCR at the word level, CRAFT): the most common, but
  ocrz would have to rebuild lines and would lose the inter-word spaces the
  recognizer reads. Poor fit.
- Baselines (Kraken, ARU-Net, cBAD): suited to handwriting and curved lines,
  but a baseline alone does not give the line's vertical extent; Kraken
  computes bounding polygons in post-processing.
- Line-region segmentation with a shrunk core (DBNet's shrink-and-dilate
  idea applied to whole lines): each connected component of the core map is
  one line, and touching lines stay separate because their cores do not
  touch. This fits best.

Recommended output: a line-core map (the x-height band, shrunk at the ends),
plus two regression channels at core pixels giving the distance to the line's
top and bottom (ascender and descender extent), so a crop box comes straight
from each component. A third channel for non-text (pictures, halftones, rules)
lets the detector replace erasure heuristics. Curved lines give curved core
components whose centerline can drive per-line dewarping later.

Reading order stays a separate, deterministic step. Kraken orders lines by a
heuristic tied to the principal text direction [11]; Orli [13] is newer work
that regresses lines directly in reading order. For ocrz, recursive XY-cut on
predicted line boxes (interval projections instead of pixel projections) is
the obvious choice. It reuses existing code and is easier than pixel XY-cut,
because pictures and stains are no longer in the projection.

## 3. Minimum design for ocrz

Constraints: stride-1 convolutions (im2col + GEMM; `ConvShape` has no stride
or dilation), ReLU, max pooling, no attention. New ops needed: nearest
upsampling, channel concatenation, sigmoid with binary cross-entropy (or Dice)
loss, and L1 loss for the two extent channels. All are small.

Scale: resize so the long side is 1,100 px (about 1/3 at 300 dpi letter, 850 x
1,100). A 10-12 pt line (about 42-50 px pitch at 300 dpi) becomes about 14-17
px; output at half of that resolution gives 7-8 px per line pitch, enough to
keep a 1-2 px core gap between touching lines. Low-resolution scans with about
14 px lines at native size should be upscaled, not shrunk. A better rule is to
pick the scale from the existing strip line-height estimate, so the median
pitch is about 16 px, with the fixed size as fallback.

Network (one sketch; widths are tunable):

| Stage | Layers | MACs per page |
|---|---|---|
| full (850x1100) | conv3x3 1→16, pool | 0.13 G |
| 1/2 | conv3x3 16→16, pool | 0.54 G |
| 1/4 | conv3x3 16→32, 32→32, pool | 0.81 G |
| 1/8 | conv3x3 32→64, 64→64, conv1x9 64→64 | 1.35 G |
| up to 1/4 | concat (96), conv1x1→32, conv3x3 32→32 | 0.72 G |
| up to 1/2 | concat (48), conv1x1→16, conv3x3 16→16, conv1x1→4 heads | 0.73 G |

About 125,000 parameters (0.5 MB as f32) and about 4.3 GMAC per page (my
arithmetic). The receptive field is about 62 px vertically (four line
pitches) and about 126 px horizontally after the 1x9 layer, wide enough to
tell a column gutter (about 25 px at this scale) from a word space (about 4
px). At an assumed 20-50 GMAC/s per core for ocrz's f32 GEMM (to be
measured), that is 0.1-0.2 s per page on one thread, against roughly 1 s to
read 40-50 lines at the measured 25 ms per line. Halving the 1/2-scale widths
cuts about a quarter of the cost. Memory: im2col scratch for the 16-channel
3x3 layer at half scale is about 34 M floats (135 MB), too much for the WASM
target; run the network on overlapping horizontal strips (for example, 256
output rows with a 32-row overlap, more than the receptive field) to bound it.

Post-processing: threshold the core map, label connected components with the
union-find already in `layout.zig`, drop tiny components, box each one with the
mean predicted top and bottom extents, scale back to page coordinates, then
XY-cut over boxes. Polarity: train with random full inversion and diagonal
seams so the detector is polarity-blind; decide per line whether to invert the
crop by comparing core and surrounding gray levels. This is the single
polarity-blind pass `real-scan-accuracy.md` proposes, and it removes the
second pass on dark pages.

## 4. Synthetic training pages

ocrz has a line renderer (`src/synth/render.zig`) and degradation
(`src/synth/degrade.zig`) but no page composer yet. Labels come free from
composition: every placed line's box and x-height band.

What the literature supports, with care about how strong the evidence is:

- Synthetic-only text detection can reach competitive real-benchmark numbers
  when placement is realistic (SynthText, F 84.2% on ICDAR 2013 [14]). The
  standard recipe in scene text is to pretrain on SynthText and fine-tune on
  the benchmark's real training set; DBNet does this (unverified).
- Document line detectors train from very little real data with heavy
  augmentation (ARU-Net, fewer than 50 pages [10]).
- Domain randomization (randomizing everything that should not matter) is
  the general principle; I found no ablation ranking document-page factors,
  so the ordering below is a judgment based on ocrz's own failure cases.

Priority of variation for ocrz: (1) layouts: columns, gutters of varying
width, headings and size changes, indents, tables, centered and ragged lines,
footnotes, and tight leading where ascenders and descenders touch; (2)
distractors: halftones, engravings with fine hatching (the 177-px line-height
failure), photos, rules, solid blocks, page borders, spine shadow; (3)
polarity: full inversion, diagonal seams, light text on dark photo panels and
dark text over dark photos; (4) paper and damage, reusing the recognizer's
degradation pipeline (stains, show-through, browning, blur, low resolution,
bilevel thresholding); (5) geometry: skew residuals, book curl, page
perspective. Negative pages with no text at all, or only pictures, keep the
false-positive rate honest.

Real data: the BnL antiqua set ocrz uses is cut into lines, so it gives no
page-level labels. Candidate page-level sets (cBAD/READ-BAD, Kraken and
eScriptorium datasets, BnL ALTO pages with line coordinates) need a license
check before use (unverified; ask BDFN). Private scans can be used for
evaluation only, never for training or committed annotations.

## 5. Risks and first experiment

Risks:

- Synthetic-to-real gap. The recognizer already showed it: architecture 3 fit
  synthetic lines better and real lines no better, and framing helped nothing
  real. A detector can score near-perfect on synthetic pages and still split
  real headings or merge real columns.
- No licensed real page labels yet, so real evaluation is end to end
  (valid-word rate), which mixes detection and recognition errors.
- Cost: a new page composer and four new ops before any result; WASM memory if
  strip tiling is skipped.
- Scale sensitivity: text far smaller or larger than training sizes fails
  silently; train across a 3x range of line pitch.

First experiment:

1. Page composer with font and text splits taken from the existing hash
   split; 500 held-out synthetic pages stratified by factor (polarity, seams,
   columns, pictures, touching lines, curl).
2. Train the network above on the GPU from scratch.
3. Synthetic metric: line-level F1 with one-to-one matching at IoU 0.5 and
   0.75, plus split and merge counts, overall and per stratum. Run the
   current `findLines` on the same pages as the baseline. Pass: learned F1 at
   IoU 0.5 at least 0.98 overall and above `findLines` in every stratum.
4. Real metric: `tools/adjudicate-scans` on the 145 local pages with the
   learned detector supplying line boxes (same recognizer). Current reference:
   39,274 valid words (88.2% of 44,529). Pass: more valid words overall, no
   lower valid-word rate, and no page losing more than 10 valid words, the
   threshold used for the valley-cut change. As a diagnostic, report line-box
   agreement with the current layout (share of boxes matched at IoU 0.5) and
   inspect the disagreeing pages.
5. If it passes, ship it as the default line source with `findLines` as the
   fallback; if it passes only on some strata, use it there (for example,
   dark or picture-heavy pages) and record which.

## Sources

1. Liao et al., Real-time Scene Text Detection with Differentiable Binarization (DBNet), AAAI 2020. https://arxiv.org/abs/1911.08947
2. Du et al., PP-OCR: A Practical Ultra Lightweight OCR System, 2020. https://arxiv.org/abs/2009.09941
3. Li et al., PP-OCRv3: More Attempts for the Improvement of Ultra Lightweight OCR System, 2022. https://arxiv.org/abs/2206.03001
4. PaddleOCR model list (PP-OCRv4_mobile_det, 4.7 MB). https://www.paddleocr.ai/main/en/version2.x/ppocr/model_list.html
5. docTR model benchmarks. https://mindee.github.io/doctr/latest/using_doctr/using_models.html
6. Wang et al., Efficient and Accurate Arbitrary-Shaped Text Detection with Pixel Aggregation Network (PAN), ICCV 2019. https://arxiv.org/abs/1908.05900
7. Zhou et al., EAST: An Efficient and Accurate Scene Text Detector, CVPR 2017. https://arxiv.org/abs/1704.03155
8. Baek et al., Character Region Awareness for Text Detection (CRAFT), CVPR 2019. https://arxiv.org/abs/1904.01941
9. Oliveira et al., dhSegment: A generic deep-learning approach for document segmentation, ICFHR 2018. https://arxiv.org/abs/1804.10371
10. Grüning et al., A Two-Stage Method for Text Line Detection in Historical Documents (ARU-Net), 2018. https://arxiv.org/abs/1802.03345
11. Kraken documentation, advanced usage (reading-order heuristic and principal text direction). https://kraken.re/5.2/advanced.html
12. Kiessling, A Modular Region and Text Line Layout Analysis System, ICFHR 2020; architecture as described in Kraken's segmentation docs (seen in search results; the link returned 404 when fetched, and the paper's full text was not read). https://kraken.re/main/_sources/advanced/segmentation.rst.txt
13. Orli (ordered regression of lines). https://pypi.org/project/orli/
14. Gupta, Vedaldi and Zisserman, Synthetic Data for Text Localisation in Natural Images (SynthText), CVPR 2016. https://arxiv.org/abs/1604.06646
