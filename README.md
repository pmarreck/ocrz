# ocrz

[![Mechatron Prime CI](https://img.shields.io/endpoint?url=https%3A%2F%2Fthelio-nixos.tail66c90.ts.net%2Fbadges%2Focrz.json&style=for-the-badge)](https://thelio-nixos.tail66c90.ts.net/mechatron-prime/)

An optical character recognition engine written in Zig, aiming to be the best
small OCR engine for CPUs and WebAssembly: the highest accuracy for a given
model size and CPU time. It trains its own recognition model, with training and
inference both in Zig.

**Status: early development.** No recognition yet. What exists today is the
project skeleton and the accuracy metrics used to measure ocrz against
Tesseract.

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

MIT. See [LICENSE](LICENSE).
