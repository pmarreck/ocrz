# Browser reader

The Elm application reads a ticket, two scanned opinions and local files
through the same WebAssembly worker. Everything is embedded in one HTML
file. Each job renders one page at a time. PDF.js supplies the pixels, and
the Zig reader finds and transcribes lines. The application never calls a
PDF text extraction API.

## Build

Run these commands from the checkout root with Nix flakes enabled.

```sh
nix build --out-link result-ocrz
nix build .#demo --out-link result-demo
nix build --no-link ".#checks.$(nix eval --impure --raw --expr builtins.currentSystem).elm"
```

The demo derivation optimizes Elm, builds the WASM module and makes two
image-only PDFs. It checks that both PDFs have two pages and no text layer.
The originals come from the Library of Congress
([Miranda](https://tile.loc.gov/storage-services/service/ll/usrep/usrep384/usrep384436/usrep384436.pdf),
[Brown](https://tile.loc.gov/storage-services/service/ll/usrep/usrep347/usrep347483/usrep347483.pdf)).
The Elm check runs the formatter, unit tests and elm-review offline.

To package the site, use the original public-track recognizer
`corpus/cache/models/exp/full-a13r.ocrz` and the multilingual language model
`corpus/cache/lm/o7m10q4l16.lm`. The generator checks both SHA-256 digests before
embedding the files. The source checkout contains no weights. Never substitute a
private model. See [training sources](../training_sources.md) and the
[noncommercial terms](../../LICENSE).

```sh
nix develop -c node docs/readme/generate.mjs
nix develop -c node tests/wasm/browser.mjs
```

Open `docs/private/site/README.html`. The browser check uses Chromium on
PATH. It compares pixels with native OCR, tests file input offline and checks
both desktop and emulated touch layouts. It writes evidence under
`docs/private/`. The full `./test` suite uses a seeded model for its worker
comparison so it can run without the publication weights.

## Publish

Pages serves the root of the generated `gh-pages` branch. Use a clean full
checkout of `yolo` at the tested commit, rebuild both outputs above and keep
the distribution in a separate worktree. On subsequent releases run
`git worktree add docs/private/gh-pages gh-pages` if it is absent. Run
`nix develop -c node docs/readme/generate.mjs --publish`, review the files
in that worktree, stage them and run its `./test`. Commit, prepare the Nix
evidence for the distribution commit and push the branch. Confirm the
deployment and retest the public URL with the expected source commit.

```sh
nix develop -c node tests/wasm/browser.mjs https://pmarreck.github.io/ocrz/README.html "$(git rev-parse HEAD)"
```

The sample fragments share one preview card. File names, uploads and
transcriptions never appear in URLs. The release includes the Elm and
PDF.js notices and a link to each original opinion.
