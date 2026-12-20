# Training ocrz

These developer commands assume a checkout with Nix flakes enabled. The
tools build uses the development shell. Training is separate from running
the ticket example.

```bash
tools/fetch-text-corpus                              # public-domain books
nix build .#training-fonts --out-link result-fonts    # pinned open fonts
nix develop -c zig build tools
zig-out/bin/ocrz-train --fonts result-fonts \
  --corpus corpus/cache/gutenberg --out model.ocrz --threads 64
```

With an NVIDIA GPU, build with `nix develop -c zig build tools -Dgpu=true`
and add `--device gpu`. CPU threads render the lines and the GPU trains on
them. See the [GPU notes](gpu.md).
`--set OPTION=VALUE` overrides any training-data option for experiments, for
example `--set profile.bilevel=0`. `--set-at STEP:OPTION=VALUE` does the same
from training step STEP on, for a staged curriculum or a final phase with
heavier damage inside one run; held-out evaluation keeps the `--set` options.

To train on every font installed on a machine: `ocrz-font-inventory scan`
records each font's hash, name-table license fields and coverage,
`tools/select-fonts` and `tools/instance-fonts` choose the faces and pin
variable-font weights, and `ocrz-train --font-list FILE --font-weight
CATEGORY=N` samples them, writing `MODEL.fonts.tsv` (the sha256 of every face
it sampled from). See the [training sources](training_sources.md).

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
Measurements so far are in [real scan measurements](plan_context/real-scan-accuracy.md).
