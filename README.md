# ocrz

[![Mechatron Prime CI](https://img.shields.io/endpoint?url=https%3A%2F%2Fthelio-nixos.tail66c90.ts.net%2Fbadges%2Focrz.json&style=for-the-badge)](https://thelio-nixos.tail66c90.ts.net/mechatron-prime/)

Turn scanned print into searchable text on your own device. ocrz reads individual lines or finds columns and lines on a page, then returns the text in reading order. Try a PDF or image in the browser, or use the command line or C API.

**[Open the interactive reader](https://pmarreck.github.io/ocrz/README.html)** · [Try a court opinion](https://pmarreck.github.io/ocrz/README.html#brown) · [Read a ticket](https://pmarreck.github.io/ocrz/README.html#ticket)

The browser and this native example pair the 8.83 MB full-a13r recognizer with a 10.85 MB language model. Here is the result on a fictional railway ticket.

```console
$ ocrz read-line --model full-a13r.ocrz --lm o7m10q4l16.lm ticket.pgm
The last train leaves at nine.
```

## Try a document

The [interactive reader](https://pmarreck.github.io/ocrz/README.html) runs the Zig engine in WebAssembly.
Read image-only excerpts of *Miranda v. Arizona* and *Brown v. Board of
Education*, change the print quality of the ticket, or drop a PDF, JPEG or
PNG into the reader. Compare each scan with the transcription, then copy or
save the text. Your files stay in your browser.

Use a browser with WebAssembly SIMD and Web Workers. The reader rasterizes
PDF pages and ignores existing text layers. It accepts files up to 20 MB,
with batch recognition for up to 12 pages. Output is plain text without
bounding boxes. Proofread the results before relying on them.

## Read a page

Build the CLI with [Nix](https://nixos.org) and flakes enabled using
`nix build --out-link result-ocrz`. CLI images are binary PGM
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

On five historical tuning pages, the native full-a13r reader with its language model used 5.9 to 6.1 CPU seconds on one thread after the kernel change in 27c7bda, down from 7.5 to 7.7 across three alternating rounds. This measurement does not predict browser speed or accuracy.

See the [native measurements and hardware](docs/plan_context/speed.md#recognizer-kernel-2026-11-03)
and [holdout results](docs/plan_context/holdout.md). Accuracy depends on the
print and model. Narrow tables, damaged lines, and text inside pictures can
cause omissions or reading-order errors. The automated parity check covers
the line and page interfaces with a seeded model. Full-corpus WASM parity is unverified.

## Development

Run `./test` for the complete local suite. Mechatron Prime checks the Linux
x86-64 package, unit tests, WebAssembly build, optimized Elm interface and
Elm tests on pushes to `yolo`. See the [browser build and release checks](docs/readme/).
[Training](docs/training.md), [source licenses](docs/training_sources.md),
and [experiment records](docs/plan_context/experiments.md) are separate from
the browser demo. The CLI and browser both use the Zig recognition core.

## Training credits

The recognizer learned from sampled lines of [GT4HistOCR](https://doi.org/10.5281/zenodo.1344132)
by Uwe Springmann, Christian Reul, Stefanie Dipper and Johannes Baiter
([2018 paper](https://arxiv.org/abs/1809.05501)).
We normalized selected transcription characters for training. The paper and Zenodo
record list [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [dataset README](https://zenodo.org/records/1344132/files/README)
lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The language model and word list use Project Gutenberg books.
See [training sources](docs/training_sources.md) for the full record.

## License and contributions

Noncommercial use, forks and pull requests are welcome. Commercial use
requires prior written permission. Read the [license](LICENSE) before
contributing. You keep your copyright and grant the maintainer the right
to relicense your contributions, including commercially. Earlier MIT
releases retain their original terms.
