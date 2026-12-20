# ocrz

[![Mechatron Prime CI](https://img.shields.io/endpoint?url=https%3A%2F%2Fthelio-nixos.tail66c90.ts.net%2Fbadges%2Focrz.json&style=for-the-badge)](https://thelio-nixos.tail66c90.ts.net/mechatron-prime/)

Turn scanned print into searchable text on your own device. ocrz reads individual lines or finds columns and lines on a page, then returns the text in reading order. Use the command line, the C API, or WebAssembly in a browser.

Here is what the native reader makes of a fictional railway ticket with the 4.04 MB run6b model, without a language model.

```console
$ ocrz read-line --model run6b.ocrz ticket.pgm
The last train leaves at nine.
```

## Try the ticket

The [interactive README source](docs/readme/page.html) builds into a single
offline file. Change the print quality, run the same recognizer in WebAssembly,
and compare the result with the original line. The page needs no server or
account. It only reads the supplied samples.

**Trained weights are unpublished.** The commands below need a local copy of
the original `corpus/cache/models/run6b.ocrz`. The generated HTML contains the
weights and stays private. From the repository root with [Nix](https://nixos.org)
and flakes enabled, run these commands.

```bash
nix build --out-link result-ocrz
nix build ".#checks.$(nix eval --impure --raw --expr builtins.currentSystem).wasm" --out-link result-readme-wasm
nix develop -c node docs/readme/generate.mjs
result-ocrz/bin/ocrz read-line --model corpus/cache/models/run6b.ocrz docs/private/ticket.pgm
```

Open `docs/private/README.html` in a browser with WebAssembly SIMD and Web
Workers. The clean ticket and native example remain readable without scripts.
This demonstration covers a single cropped line. The WebAssembly API returns
text without bounding boxes.

## Read a page

Build the CLI with `nix build --out-link result-ocrz`. Images are binary PGM
or PPM. Use `-` to read from standard input. Supply your own compatible
recognizer and, optionally, a language model to guide word choice.

```bash
result-ocrz/bin/ocrz read-page --model MODEL.ocrz page.pgm
result-ocrz/bin/ocrz read-page --model MODEL.ocrz --lm LANG.lm page.pgm
result-ocrz/bin/ocrz read-settings --lm LANG.lm --lm-weight 0.2
result-ocrz/bin/ocrz score --json truth.txt output.txt
```

`read-settings` prints the effective options as JSON without reading an image.
`score` compares UTF-8 text by Unicode character and whitespace-separated word.
Corpus rates divide total edits by total reference length. See the
[C interface](include/ocrz.h) and [WASM example](tests/wasm/read_line_test.mjs)
for loading a model and working with byte buffers.

The optional word layer uses a character language model and lexicon to
choose among likely readings. Build one from plain text with
`ocrz-lm-build --out LANG.lm TEXT...`. To reproduce an evaluation,
`tools/eval-inputs` records the settings and hashes of the reader, models,
and pages. `tools/eval-compare --vary KEY A B` flags other changed inputs.

## Evidence and limits

On five historical tuning pages, the native full-a13r reader with its language model used 5.9 to 6.1 CPU seconds on one thread after the kernel change in 27c7bda, down from 7.5 to 7.7 across three alternating rounds. This measurement does not predict browser speed or run6b accuracy.

See the [native measurements and hardware](docs/plan_context/speed.md#recognizer-kernel-2026-11-03)
and [holdout results](docs/plan_context/holdout.md). Accuracy depends on the
print and model. Narrow tables, damaged lines, and text inside pictures can
cause omissions or reading-order errors. The automated parity check covers
one synthetic line with a seeded model. Full-corpus WASM parity is unverified.

## Development

Run `./test` for the complete local suite. Mechatron Prime checks the Linux
x86-64 package, unit tests, and WebAssembly build on pushes to `yolo`.
[Training](docs/training.md), [source licenses](docs/training_sources.md),
and [experiment records](docs/plan_context/experiments.md) are separate from
the browser demo. The CLI and browser both use the Zig recognition core.

## License and contributions

Noncommercial use, forks and pull requests are welcome. Commercial use
requires prior written permission. Read the [license](LICENSE) before
contributing. You keep your copyright and grant the maintainer the right
to relicense your contributions, including commercially. Earlier MIT
releases retain their original terms.
