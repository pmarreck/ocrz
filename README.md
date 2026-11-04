# ocrz

[![Mechatron Prime CI](https://img.shields.io/endpoint?url=https%3A%2F%2Fthelio-nixos.tail66c90.ts.net%2Fbadges%2Focrz.json&style=for-the-badge)](https://thelio-nixos.tail66c90.ts.net/mechatron-prime/)

An optical character recognition engine written in Zig, aiming to be the best
small OCR engine for CPUs and WebAssembly: the highest accuracy for a given
model size and CPU time. It trains its own recognition model, with training and
inference both in Zig.

**Status: early development.** ocrz reads text lines and whole pages, but it
is not yet as accurate as Tesseract on real scans. Trained models are not yet
published.

What works today:

- A line recognizer (about 1M parameters, 4 MB) trained in Zig on synthetic
  lines rendered from public-domain books and open fonts, then degraded to look
  like real scans: aged paper, coffee stains, water damage, show-through,
  book-spine curl, skew, ink spread and wear, blur, noise, low resolution and
  1-bit thresholding.
- Page reading: skew correction, Sauvola local binarization (stains stay
  paper) and recursive XY-cut layout analysis find columns and lines in
  reading order; halftones, photos and solid blocks are not read as text.
- The same recognition code runs natively and in the WebAssembly module, and
  a test requires both to produce identical text.

## Design

- A pure Zig core that performs no I/O.
- A C ABI (`include/ocrz.h`) as the public interface. Buffers are passed as
  pointer plus byte length, so embedded NUL bytes are ordinary data.
- A C command-line tool that uses only that C ABI.
- A WebAssembly module with no imports (`zig build wasm`).

## Measuring accuracy

`src/metrics.zig` computes character and word edit counts against ground truth
(Levenshtein distance over Unicode scalar values or whitespace-separated
words). Corpus error rates sum the edits and the reference lengths across
pages instead of averaging per-page ratios. Claims about beating other engines
will come from a differential harness run on fixed evaluation sets whose ground
truth is independent of ocrz.

## Using it

```bash
ocrz read-line --model MODEL.ocrz line.pgm   # one text line
ocrz read-page --model MODEL.ocrz page.pgm   # every line on a page
ocrz read-page --model MODEL.ocrz --lm LANG.lm page.pgm   # with the word layer
ocrz score truth.txt output.txt              # character and word error rates
ocrz read-settings --lm LANG.lm --lm-weight 0.2   # the settings a read would use, as JSON
```

Images are binary PGM or PPM; `-` reads from stdin. `--lm FILE` decodes
through the word layer: the recognizer's output becomes a pruned character
lattice, and a beam search picks the reading using a character n-gram
language model and a lexicon from the LM file (`--no-lm` turns it off).
`ocrz-lm-build --out LANG.lm TEXT...` (built by `zig build tools`) makes an
LM file from plain text. The C API in `include/ocrz.h` offers the same
operations (`ocrz_model_load`, `ocrz_lm_load`, `ocrz_read_line`,
`ocrz_read_page`, and `ocrz_read_line_with` / `ocrz_read_page_with` with an
`ocrz_read_options` struct).

`ocrz read-settings` takes the same options as `read-page` and prints every
reading setting they give, defaults filled in, without reading anything.
`tools/eval-inputs` records that, together with hashes of the reader, the
models, the LM and the scored pages, beside each evaluation;
`tools/eval-compare --vary KEY A B` then fails when two evaluations differ in
any input besides KEY, so a score difference is not credited to the wrong
change.

## Training

```bash
tools/fetch-text-corpus                              # public-domain books
nix build .#training-fonts                           # pinned open fonts
zig build tools
zig-out/bin/ocrz-train --fonts $(nix build .#training-fonts --print-out-paths) \
  --corpus corpus/cache/gutenberg --out model.ocrz --threads 64
```

With an NVIDIA GPU, build with `zig build tools -Dgpu=true` and add
`--device gpu`: CPU threads render the lines and the GPU trains on them, about
four times faster than 64 CPU threads on an RTX 3080 Ti (see `docs/gpu.md`).
`--set OPTION=VALUE` overrides any training-data option for experiments, for
example `--set profile.bilevel=0`. `--set-at STEP:OPTION=VALUE` does the same
from training step STEP on, for a staged curriculum or a final phase with
heavier damage inside one run; held-out evaluation keeps the `--set` options.

To train on every font installed on a machine: `ocrz-font-inventory scan`
records each font's hash, name-table license fields and coverage,
`tools/select-fonts` and `tools/instance-fonts` choose the faces and pin
variable-font weights, and `ocrz-train --font-list FILE --font-weight
CATEGORY=N` samples them, writing `MODEL.fonts.tsv` (the sha256 of every face
it sampled from). See `docs/training_sources.md`.

Synthetic text gives rare characters far more weight than real text does.
`ocrz-prior-correct --corpus DIR --model IN --out OUT --alpha 1.5` folds a
label-prior correction into a trained model's output bias; on real newspaper
lines it lowered the first model's character error rate from 15.6% to 12.3%.

Fonts and books are split into training and held-out sets by a hash of the
file name, so evaluation uses fonts and texts the model never saw.
`tools/compare-tesseract` runs ocrz and Tesseract 5.5.3 (default and
`tessdata_best` models) on the same images and reports error rates and time;
`tools/eval-ocrz` scores one model quickly. `tools/prepare-bnl-eval` builds
real-scan line sets from the CC0 BnL newspaper ground truth: a test set, and
(`SPLIT=val`) a disjoint validation set for choosing recipes and settings.
Measurements so far are in `docs/plan_context/real-scan-accuracy.md`.

## Building and testing

Requires [Nix](https://nixos.org) with flakes.

```bash
./build          # ReleaseFast native build into zig-out/
./build --debug  # Debug build
./test           # every test suite
```

Continuous integration runs on Mechatron Prime CI, the project's self-hosted
Nix build service, for every push to `yolo`.

## License

All rights reserved; the repository is private for now. See [LICENSE](LICENSE).
