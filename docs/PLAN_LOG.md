# PLAN log

Completed PLAN.md items retired by plan-retire, oldest retirement first.

## Retired 2026-10-21

- [x] [PLAN] Settle INTENT.md with SCS: own model, broad corpus, public MIT repo, WASM, all-Zig training on local hardware (2026-10-20 22:10 EDT)
- [x] [PLAN] Receipt to orchestrator; walking-brief questions reported answered in chat (2026-10-20 22:00 EDT)
- [x] [PLAN] Public GitHub repo pmarreck/ocrz with Mechatron Prime CI (package, ReleaseSafe tests, WASM) (2026-10-20 22:28 EDT)
- [x] [PLAN] Scaffold: Zig core, C ABI, C CLI, flake.nix, ./build, ./test, ./fuzz, private-data gate (2026-10-20 22:40 EDT)
- [x] [PLAN] CER/WER metrics, `ocrz score`, PNM decode, corpus license survey (2026-10-20 22:33 EDT)
- [x] [PLAN] Synthetic line renderer, scan degradations, ordered policy with ink-margin caps (2026-10-20 22:47 EDT)
- [x] [PLAN] NN core: packed SIMD GEMM, CTC, conv/pool/ReLU/linear layers, model, Adam, weights format (2026-10-20 23:10 EDT)
- [x] [PLAN] Trainer: data-parallel CTC, 600 lines/s on 64 cores; run1 started (2026-10-20 23:21 EDT)
- [x] [PLAN] Inference: readLine in core, C ABI model load/read_line, `ocrz read-line` (2026-10-20 23:30 EDT)
- [x] [PLAN] Tesseract harness on held-out synthetic lines; step 500: ocrz 23.9% CER vs Tesseract best 19.7% (2026-10-20 23:45 EDT)
- [x] [PLAN] Private scan inventory: 342 OCR-layered scans of 2,501 PDFs, in corpus/private/ (2026-10-20 23:05 EDT)
- [x] [PLAN] WASM exports model load, read_line, read_page; differential test vs native (2026-10-21 00:10 EDT)
- [x] [PLAN] Architecture v2 (one CTC frame per 2 columns, same parameter shapes) implemented, --architecture 2 (2026-10-21 01:00 EDT)
- [x] [PLAN] Inference framing with paper-colored margins: BnL 150 lines 66.9% -> 22.9% CER (2026-10-21 00:30 EDT)
- [x] [PLAN] Layout v1: Otsu + recursive XY-cut, read_page in core/C ABI/WASM/CLI (2026-10-21 00:45 EDT)
- [x] [PLAN] Training: four-sided tight crops, inference-identical framing, ASCII-weighted symbol soup; run2 at SCHED_IDLE (2026-10-21 01:08 EDT)
- [x] [PLAN] Real-scan eval: BnL antiqua 1,015 lines; Tesseract best 7.27% / default 8.67% / ocrz run1 17.91% CER (2026-10-21 01:15 EDT)
- [x] [PLAN] Email SCS #2: BnL real-scan results (ocrz 17.9% vs Tesseract best 7.3% CER), Mac disk nearly full (2026-10-21 01:29 EDT)
- [x] [PLAN] GPU spike: Zig kernel -> PTX -> CUDA driver API runs correctly on the 3080 Ti; docs/gpu.md (2026-10-21 01:15 EDT)
- [x] [PLAN] CTC on rescaled probabilities: 5.5 -> 2.4 ms per 300-frame line (done 2026-10-21 02:12 EDT, 0590dab)
- [x] [PLAN] GPU training: `ocrz-train --device gpu`, packed micro-batches, split-K weight gradients, pipelined rendering; ~1,300 lines/s at 16 threads vs ~600 CPU at 64 (done 2026-10-21 02:17 EDT, 18e6bef)
- [x] [PLAN] CTC on the GPU: 2,300 lines/s with 16 render threads (done 2026-10-21 02:24 EDT, 74480d8)
- [x] [PLAN] Layout: deskew (private page 16.3% -> 14.4% CER) and Sauvola binarization (done 2026-10-21 02:33 EDT, d19ae18)
- [x] [PLAN] Simulate 1-bit (bilevel) scans in training; `--set` sample-option overrides for ablations (done 2026-10-21 02:42 EDT, 7b0c115)
- [x] [PLAN] Non-text bands (halftones, photos, solid blocks) are not read as text (done 2026-10-21 02:49 EDT, 43ba3ab)
- [x] [PLAN] Notified docscan that ocrz_read_page exists, with accuracy caveats (done 2026-10-21 03:08 EDT)
- [x] [PLAN] Layout: headings spanning columns, including ones set close above them; speed measured fine (219 ms per 9-Mpixel page) (done 2026-10-21 03:10 EDT)
- [x] [PLAN] Label-prior correction tool; first model 15.6% -> 12.3% test CER (done 2026-10-21 03:30 EDT, c3cb524) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Fix scoring of a final newline (inflated all reported CERs by about 2.4 points) (done 2026-10-21 03:38 EDT, fb87ccb)
- [x] [PLAN] Run 3 stopped at step 5000 (val 19.4%: the framed lineage) instead of continuing (done 2026-10-21 03:56 EDT)
- [x] [PLAN] Layout: erase rules, bars and picture-sized components before XY-cut (done 2026-10-21 04:15 EDT, db1811b)
- [x] [PLAN] Corrected Tesseract on BnL test (eng+deu+fra): best 4.89%, default 6.29% CER (done 2026-10-21 04:22 EDT)
- [x] [PLAN] Found why run2 read real scans worse: training-time framing (val 19.0% framed vs 8.8% unframed); framing now off (done 2026-10-21 04:31 EDT, 08f1b63) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Fix GPU-trainer host memory growth (cross-thread frees in SmpAllocator; run 4 OOM at step ~9400, 43 GB) (done 2026-10-21 05:31 EDT, cb45f0f)
- [x] [PLAN] Run 4: unframed recipe to step 16500 on the GPU with Fraktur fonts, prior alpha 1.0; test CER 6.22% engine, 4.68% with LM (Tesseract-best 4.89%) (done 2026-10-21 06:11 EDT, da12363) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Architecture 2 vs 1: no accuracy or doubled-letter difference, 1.5x slower training; architecture 1 stays (done 2026-10-21 06:50 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Layout: line height from vertical strips and component erasure relative to it; engraving page 9 -> 255 words, dense reference sheet 322 -> 1136 (done 2026-10-21 06:52 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Ablation v6, full recipe framed: 16.8% vs 7.7% unframed, framing stays off (done 2026-10-21 06:59 EDT)
- [x] [PLAN] Repo made private (SCS, 2026-10-21 09:07 EDT) (done 2026-10-21 09:10 EDT)
- [x] [PLAN] License: all rights reserved (SCS) (done 2026-10-21 09:20 EDT)
- [x] [PLAN] Architecture 3 (third temporal layer) vs 1 from scratch: better on synthetic, not on real lines; architecture 1 stays (done 2026-10-21 07:50 EDT)
- [x] [PLAN] Apple Vision baseline: test 4.19% (correction on), validation 3.36% (after an ordering fix); ocrz + LM 4.68% test (done 2026-10-21 11:33 EDT)
- [x] [PLAN] Quotes: ocrz score --fold-quotes and both scores from score-pages; reader output keeps printed quotes (optional folding output layer deferred) (done 2026-10-21 13:58 EDT, 51fe766)

## Retired 2026-10-22

- [x] [PLAN] Word layer gap analyzed: no search errors, all scoring errors; wider beams and re-weighting recover <0.05 pt held-out (done 2026-10-21 14:25 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Fonts: inventory of both machines (6,604 faces, none forbid training), selection 7,029 faces / 2,145 families with weight instances, --font-list + MODEL.fonts.tsv; matched fine-tune: NOD -0.24 pt (p < 1e-4), BnL val within noise (done 2026-10-21 17:00 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Synthetic line review: SCS looked through the 120-line sample and found it realistic (no per-line verdicts saved) (done 2026-10-21 16:00 EDT)
- [x] [PLAN] Reader marks batch 1: SCS judged all 24 realistic, texts and colors as asked (done 2026-10-21 16:05 EDT)
- [x] [PLAN] Handoff format by experiment: tie on validation (3.73% both); lattice chosen as the more general container (test gap unconfirmed) (done 2026-10-21 14:05 EDT, aa9a640)
- [x] [PLAN] Paired significance test: ocrz-paired (bootstrap CI + sign-flip p) over ocrz-lm-eval --lines-out; on validation only multilingual vs English LM is significant (+0.18 points, p < 1e-4); top-k, full logits, word scores and the LM file are within noise (done 2026-10-21 16:05 EDT)
- [x] [PLAN] Synthetic pages step 1 + damage part 1: src/synth/page.zig, page_damage.zig, ocrz-synth-pages, ocrz-page-eval, truth format docs/synthetic-page-truth.md (done 2026-10-21 17:30 EDT)
- [x] [PLAN] Word layer in the reader: core lattice/beam/LM file, ocrz_lm_load + read_*_with, `--lm`, WASM; BnL val 5.24% -> 3.70%, NOD 3.22% -> 2.68% strict (p < 1e-4) (done 2026-10-21 18:10 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Run 7 (from scratch, expanded fonts + 117 books): BnL val 2.00% vs run6b 2.15% (-0.15, p = 0.004); NOD 3.08% vs 3.22% (p = 0.13), worse than ft-expanded 2.95% (done 2026-10-21 18:40 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Rule out NOD overlap with the LM books: no shared book; 6 pages quote the King James Bible, at most 0.01 points of inflation (done 2026-10-21 21:40 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Private track (SCS, 2026-10-21; INTENT.md): evaluation-overlap filter (word 8-grams against NOD and the BnL test and validation lines), test first, gating every private source: `ocrz-overlap` (done 2026-10-21 22:40 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Private track: EPUB books to deduplicated plain text in corpus/private: 709 books, 546M characters, 23 overlapping lines removed (done 2026-10-21 22:40 EDT)
- [x] [PLAN] Private track: classify PDFs as born-digital or scanned; render born-digital pages with line boxes and text-layer truth: tools/pdf-lines, first pass 50,472 selected lines from 98 documents (done 2026-10-21 23:26 EDT) (context: docs/plan_context/pdf-lines.md)
- [x] [PLAN] NOD error breakdown vs Tesseract by class: tools/error-breakdown; half the gap was reading order (moved 0.61 vs 0.12 pt) (done 2026-10-22 13:45 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Layout: monospaced single-column pages split at every word gap by XY-cut: fixed by the gutter-support rule (monospace P 0.15 -> 0.62, R 0.51 -> 0.91) (done 2026-10-22 13:55 EDT)
- [x] [PLAN] Layout: XY-cut gutters need ink on both sides over more than one line (or 3+ line heights wide): NOD 2.52% -> 2.18% (p = 0.0001), synthetic clean-text P 0.59 -> 0.87, R 0.89 -> 0.97 (done 2026-10-22 13:55 EDT) (context: docs/plan_context/real-scan-accuracy.md)

## Retired 2026-10-23

- [x] [PLAN] Fine-tune ft-expanded on BnL + 50k private PDF lines vs matched control: PDF lines hurt BnL (+0.17, p = 0.0001), NOD flat; control (more steps) BnL -0.13 (done 2026-10-22 14:00 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Layout: refined line height is the height-weighted median of runs up to 4 first estimates (hatching made a086 read 9 px): NOD 2.18% -> 1.71% (p = 0.0001), 0.19 pt behind Tesseract (done 2026-10-22 14:10 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] read-page drops lines read as a lone vertical stroke (I l | 1 !): NOD 1.677% -> 1.650% (p = 0.0002) (done 2026-10-22 14:45 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Layout: a supported gap with a side 1-6 line heights wide is a table, read row by row: NOD 1.715% -> 1.677% (p = 0.047) (done 2026-10-22 14:20 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Third arm (BnL only at real_fraction 0.35): fewer synthetic lines did not hurt (BnL -0.06 vs control); the PDF lines cost +0.235 BnL (p = 0.0001) (done 2026-10-22 15:00 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Small capitals restored from ink height (src/small_caps.zig): NOD 1.650% -> 1.420% (p = 0.0001), Tesseract-best 1.520% (paired -0.10, p = 0.39); no measurable time cost (done 2026-10-22 17:25 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Speed: read-page reads lines on worker threads (--threads, default one per core; text identical for any count): 1.13 -> 0.47 s/page at 16 threads (done 2026-10-22 17:45 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Speed: page-level work threaded, sliding-window Sauvola, prefix-sum XY-cut, inference-only forward with reused buffers: 0.93 s/page on 1 thread, 0.275 s on 16; Tesseract-best 2.29 s and 1.67 s (done 2026-10-22 18:20 EDT) (context: docs/plan_context/real-scan-accuracy.md)

## Retired 2026-10-24

- [x] [PLAN] Small capitals as an output choice: --small-caps keep (default), lower (NOD convention) or tag (<sc>Charles Booth</sc>, entities escaped); NOD lower and keep byte-identical to the previous readings (done 2026-10-22 21:15 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN] Small-caps detection checked off NOD (ocrz-synth-small-caps): precision 0.997, recall 0.419 -> 0.511 after mixed-case words and emphasis; NOD 1.420% -> 1.388% (p = 0.0001) (done 2026-10-22 21:30 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN › Fonts next: separate fonts from books (run 7 with the 45 boo…] Small capitals in training lines (--set small_caps=0.1): fine-tune ftsc-10 cuts rendered small-caps misreads 40% -> 17%, detection recall 0.49 -> 0.83; NOD and BnL unchanged vs a matched control (done 2026-10-23 09:30 EDT) (context: docs/plan_context/real-scan-accuracy.md)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and core… › Scaling sweep: width and depth at 0.5x/1x/2x/4x parameters; …] Architecture ids 11-16: 0.5x, 0.75x, 1.5x, 2x widths and 4 temporal convolutions at 1x and 1.5x (done 2026-10-23 11:45 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and core… › Larger held-out sets: more BnL validation lines and NOD page…] UNLV-ISRI 3B (1,385 pages, zone crops; ft-expanded 8.05% vs Tesseract best 2.36%) and 8 NOD noise variants as eval-only sets (done 2026-10-23 12:15 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and core…] Layout: erase dot screens and salt-and-pepper specks; fixed-pitch double spaces no longer split lines or make false columns (UNLV 8.05% -> 6.48%, NOD 1.388% -> 1.298%, NOD salt-and-pepper 100% -> 25.6%) (done 2026-10-23 13:35 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and core… › Larger held-out sets: more BnL validation lines and NOD page…] IMPACT/BHL (2,165 antiqua book pages, CC-BY 3.0): ft-expanded 19.53% vs Tesseract 6.64%, nearly all from the Conchologia volume (done 2026-10-23 16:20 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and core…] Tables read line by line across cells; gutters wider than 1.7 measured word spaces (2.0 for short ones); dust-tolerant gaps; specks painted out before deskew and line crops: UNLV 6.48% -> 4.31%, BHL 19.53% -> 20.22% (Conchologia still broken), NOD 1.298% -> 1.295%, NOD salt-and-pepper 25.6% -> 3.2% (done 2026-10-23 21:15 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and core…] BHL Conchologia two-column pages: faint broken column rules bridged inside gutters; BHL 20.22% -> 15.43%, Conchologia 56.4% -> 40.2% (done 2026-10-23 22:50 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and core…] Training admission: Mechatron Prime granted the ocrz_training label (18,000 s) for the 6,000-step sweep profile and one full 16,500-step run of architecture 13 or 16; one GPU training job at a time (done 2026-10-23 23:10 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and core… › Larger held-out sets: more BnL validation lines and NOD page…] Tapuscorpus (4,329 French typewritten lines, CC-BY 4.0): ocrz 16.50% -> 10.91% after trimming loose line crops, Tesseract 11.76% (done 2026-10-23 23:35 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and core…] Decoder: punctuation inside numbers is LM-neutral (a separator costs the likeliest digit; the digit after it is scored without it): Tapuscorpus 10.912% -> 10.888%, UNLV 4.368% -> 4.302%, BHL +0.008 (context: docs/plan_context/experiments.md) (done 2026-10-24 01:30 EDT)

## Retired 2026-10-27

- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Decoder: the LM is neutral between straight and typographic quotes (family probability; context folded): Tapuscorpus 10.888% -> 10.582% (context: docs/plan_context/experiments.md) (done 2026-10-24 01:50 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] UNLV scored as the ISRI accuracy tool does (`ocrz score --wildcard '~'`): ocrz 3.357% vs Tesseract best 1.409% (was 4.292% vs 2.362%) (context: docs/plan_context/experiments.md) (done 2026-10-24 03:00 EDT)

## Retired 2026-10-28

- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Full-length 1.5x model (full-a13): Tapuscorpus -1.79, BnL -0.33, UNLV -0.10, BHL -0.18, NOD flat; 8.8 MB, about 1.5x slower (context: docs/plan_context/experiments.md) (done 2026-10-24 03:20 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Q8 weight storage: model format version 2 and ocrz-quantize; full-a13 8.8 MB -> 2.48 MB at no measured accuracy cost (context: docs/plan_context/experiments.md) (done 2026-10-24 04:20 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Typewriter faces keep straight quotes in synthetic lines: Tapuscorpus -0.28 and -0.35 on two seed pairs (ea1c616) (context: docs/plan_context/experiments.md) (done 2026-10-24 04:25 EDT)

## Retired 2026-10-30

- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Columns whose gutter drifts down the page (residual skew) are read column by column: BHL 8.30% -> 7.20%, Conchologia 16.6% -> 12.9%, UNLV +0.006 (context: docs/plan_context/experiments.md) (done 2026-10-24 07:15 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Lines kept from the inverted pass are read where the line they replace was (NOD h011, UNLV -0.046) (context: docs/plan_context/experiments.md) (done 2026-10-24 04:45 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Leaning gutters on curled pages (deskew shear), run-heads over the gutter, faint rule fragments bridged: BHL 7.20% -> 6.69% (p 0.003) (context: docs/plan_context/experiments.md) (done 2026-10-24 08:35 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Text columns whose few breaks line up are no longer read as a table (Conchologia 0127 -2,848 edits; UNLV and NOD unchanged) (context: docs/plan_context/experiments.md) (done 2026-10-24 09:35 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] BHL scored with small capitals kept, as its transcriptions write them (NOD's lowercase them): BHL 6.60% -> 5.60% vs Tesseract 6.64%; Conchologia 8.15% vs 9.77% (context: docs/plan_context/experiments.md) (done 2026-10-24 09:45 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Phantom one-letter words in blank gaps: a 2-nat lattice beam inside runs of 16+ blank frames; UNLV -0.188, NOD -0.033, BHL -0.048, BnL and Tapuscorpus unchanged (context: docs/plan_context/experiments.md) (done 2026-10-27 22:05 EDT)

## Retired 2026-10-31

- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Page-level speed against Tesseract: ocrz 2.1-3.6x faster a page on one core, 4-7x on 12; startup 60 ms vs 130-259 ms (context: docs/plan_context/speed.md) (done 2026-10-27 23:45 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Narrow gutters in three-column gothic index pages (SETAF Bible index: lines read across columns, 74% vs Tesseract 25%, three tuning pages) (context: docs/plan_context/experiments.md) (done 2026-10-28 06:40 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Input height 48 and 64 vs 32: height comes from the architecture (a1220e5, ids 17 and 18); 48 px from scratch: historical tuning -2.20, BnL -0.23, Tapuscorpus -0.22, UNLV unchanged; 64 px worse everywhere but BnL (historical +5.43, UNLV +0.36, Tapuscorpus +2.11): next full run at 48 px (context: docs/plan_context/experiments.md) (done 2026-10-28 08:55 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Ligatures æ œ Æ are rarely read (BHL truth 981/848/230, read 701/280/5): sample.Options.ligatures sets ae/oe as æ/œ where print did; screen at 0.1 on two seeds and score BHL pages with each fine-tune; screened on two seeds (fa13-lig): no change in ligatures read on BHL, not adopted at 0.1 (context: docs/plan_context/experiments.md) (done 2026-10-29 12:00 EDT, estimated)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Long s (ſ) as its own class (5,644 long s read as f on the …] ſ is already a class (U+017F) but was untrained; the LM reads ſ as s (48d8085) (done 2026-10-28 08:57 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Long s (ſ) as its own class (5,644 long s read as f on the …] Training text with ſ placed by rule (text.longS: round s word-finally and before f) on options.long_s of book lines, only in faces with the glyph (Face.of checks the font) (done 2026-10-28 09:20 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Long s (ſ) as its own class (5,644 long s read as f on the …] Fine-tune with long_s 0.3: historical tuning -1.85/-1.72 folded, holdout -2.14 (p 0.0001), Tapuscorpus +0.135 on one seed (context: docs/plan_context/experiments.md) (done 2026-10-30 11:40 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Long s (ſ) as its own class (5,644 long s read as f on the …] --long-s keep|fold in the CLI (also /long-s) and C API (ocrz_read_options.long_s, OCRZ_LONG_S_*); ocrz has no ASCII output mode yet, which should fold when added (done 2026-10-30 11:50 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Narrow gaps beside page-edge strips (SCS flagged the holdout losses as significant): edge sides narrower than a text column count as strips only with ink between the text rows (ng13): historical tuning -0.277, holdout second look -0.20 (p 0.0001), cremma-lat and gallica-17e still a little above f6e398a (context: docs/plan_context/holdout.md) (done 2026-10-30 12:10 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Long s (ſ) as its own class (5,644 long s read as f on the …] ſ (long_s 0.3) is in the next full run's recipe (done 2026-10-30 12:20 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Long s (ſ) as its own class (5,644 long s read as f on the …] GT4HistOCR checked and logged in docs/training_sources.md: CC-BY-4.0 (Zenodo) or CC-BY-SA-4.0 (README), no overlap with holdout or tuning works, two same-author books excluded; tools/gt4histocr-label and tools/prepare-gt4histocr (done 2026-10-31 00:00 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Long s (ſ) as its own class (5,644 long s read as f on the …] Fine-tune with the GT4HistOCR sample as a second --real directory (fa13-gt4): historical tuning 18.95% -> 15.00% (Tesseract script models 16.92%), vd-sbb 16.87 -> 12.10, NOD -0.08, UNLV +0.056 (context: docs/plan_context/experiments.md) (done 2026-10-31 00:55 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Long s (ſ) as its own class (5,644 long s read as f on the …] fa13-gt4 replicated on seed 32 (-3.84); with real lines blackletter weight 2 is as good as 20 (historical +0.06, Tapuscorpus -0.11), so the full run takes weight 2, the Freie Fraktur faces and the GT4HistOCR sample (done 2026-10-31 02:00 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Long s (ſ) as its own class (5,644 long s read as f on the …] More blackletter fonts with a real ſ glyph: the five Freie Fraktur faces with ſ load (Maguntia16 is rejected for no basic Latin); faces at weight 20 gave historical tuning -0.84/-0.76 on two seeds, but with GT4HistOCR real lines weight 2 is as good, so the full run takes the faces at weight 2 (context: docs/plan_context/experiments.md) (done 2026-10-31 02:00 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Typewritten text recognition: doe3 pages without tables 4.11…] Typewriter strikes (0a6fce5): page-level UNLV -0.019 and -0.035 (doe3 -0.034, -0.067) on two seeds, so typewriter_strikes 0.5 joins the full run (done 2026-10-31 03:15 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Combined recipe checked from scratch on the 48 px sweep profile instead of as a fine-tune (sw17-r2 vs sw17-h48): historical tuning -7.37, UNLV -0.116, NOD -0.085, Tapuscorpus -0.478, BnL -0.048 (n.s.); nothing loses (context: docs/plan_context/experiments.md) (done 2026-10-31 05:45 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Historical print: tuning pages built (1,009 pages, outside t…] French antiqua omissions: tightly set italic lines joined by long strokes were read as one line because lineCut wanted a dense band of half the line height; a third across a clean valley (at most an eighth of the peak): historical tuning -0.74, ocr17 11.96 -> 9.13, fondue16 13.61 -> 11.28, BHL and UNLV unchanged (context: docs/plan_context/experiments.md) (done 2026-10-31 06:30 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Heavy blur: NOD color blur now 9.42% vs Tesseract 22.86% (fa13-gt4w2); bilevel blur 53.0% vs 51.7% is mostly pages blurred and thresholded beyond reading by eye (124 of 322 nearly empty for both engines) (context: docs/plan_context/experiments.md) (done 2026-10-31 06:45 EDT)

## Retired 2026-11-01

- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Scanner-bed strips beside the page are read as lines (SETAF …] Page-edge strips beside a wide gap were taken for a table's column, so no column was cut (OCR17 Pradon 0038); an edge side counts as page edges with ink on nine tenths of the rows and between the text rows: historical tuning -0.455, every collection better, BHL, UNLV and NOD flat (context: docs/plan_context/experiments.md) (done 2026-10-31 07:30 EDT)

## Retired 2026-11-02

- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Scanner-bed strips beside the page are read as lines (SETAF …] Bands of joined lines dropped as pictures when one heavy row set the dense-band bar (Racine 1676 0049): across a clean valley the dense band is measured against the side's typical heavy row: historical tuning -0.385 (ocr17 8.82 -> 6.97), BHL, UNLV and NOD flat (context: docs/plan_context/experiments.md) (done 2026-10-31 08:10 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Scanner-bed strips beside the page are read as lines (SETAF …] Bands too tall for a line whose lowest middle row lay under a short line were dropped (vd-sbb durrgeda 51); emitText's lineCut tries up to six candidate rows: historical tuning -0.055 (p 0.03), other sets flat, holdout -0.013 (n.s., not confirmed) (context: docs/plan_context/experiments.md) (done 2026-10-31 09:05 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Scanner-bed strips beside the page are read as lines (SETAF …] Hairline page edges broken into pieces became line boxes read as "Ill" (Guillet 1546); looksLikeText rejects boxes under 2/5 of a line height wide: historical tuning -0.076, BHL -0.002, UNLV -0.005, NOD -0.022 (all p <= 0.0002); holdout 13.334 -> 13.243 (p 0.0001) (context: docs/plan_context/experiments.md) (done 2026-10-31 12:02 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Scanner-bed strips beside the page are read as lines (SETAF …] Engraving hatching cut into line-height bands read as junk (Montenay 1567, Sceve 1544 emblems: about 800 inserted characters); a long-run hatching rule was rejected: historical tuning -0.022 but UNLV +0.016, dropping reverse-type headings; Sceve woodcuts untouched (context: docs/plan_context/experiments.md) (done 2026-10-31 12:40 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Scanner-bed strips beside the page are read as lines (SETAF …] Picture junk by confidence: page-reading floor 0.7 instead of 0.6: historical tuning -0.405, BHL -0.023, UNLV -0.011, NOD -0.201; holdout 13.243 -> 12.721 (p 0.0001); 0.75 and 0.8 drop UNLV table cells (context: docs/plan_context/experiments.md) (done 2026-10-31 13:40 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Scanner-bed strips beside the page are read as lines (SETAF …] splitTallLines' reference is the median box height, which merged pairs push up (betrdrzwt 61: 7 of 29 boxes are pairs, bound 109 px against pairs of 93 to 106); the lower third: historical tuning -0.044 (p 0.04), others flat; holdout 12.721 -> 12.493 (p 0.0002) (context: docs/plan_context/experiments.md) (done 2026-10-31 14:05 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores… › Scanner-bed strips beside the page are read as lines (SETAF …] Recheck the page-reading confidence floor for full-a17: 0.65 worse on three sets, 0.75 mixed (historical -0.03, UNLV +0.04), so 0.7 stays (context: docs/plan_context/experiments.md) (done 2026-10-31 15:42 EDT)

## Retired 2026-11-03

- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Full run 1.5x at 48 px (full-a17, architecture 17, 16,500 steps from scratch, sw17-r2 recipe) trained in 5 h 10 min: against fa13-gt4w2 historical tuning 12.69 -> 11.17, BHL -0.13, UNLV -0.15, NOD -0.08, BnL and Tapuscorpus flat; holdout 12.49 -> 11.39; costs 1.72x slower reading on one core, 10.3 MB; not adopted: against the matched 32 px run the holdout gain is 0.18 points (11.311 vs 11.487), so full-a13r is the reference and architecture 13 stays; full-a17 kept as the slower, more accurate option (context: docs/plan_context/experiments.md) (done 2026-10-31 18:25 EDT)
	- [x] Judge 48 px against 32 px with the recipe held fixed, not full-a17 against full-a13 (the recipe changed too; SCS 2026-10-31): sw13-r2 (32 px, new recipe, 6,000 steps) against sw17-r2, then one matched full-length 32 px run (architecture 13, 16,500 steps, new recipe, 18,000 s bound) approved by Mechatron Prime 2026-10-31 11:21; both held until its receipt that the ceiling is restored to 18,000 s (never under the 36,000 s bound), sweep before the full run, one GPU job at a time; weigh the gain against about 2x training time and the slower reading: tuning historical +0.558, BHL +0.183, BnL +0.146 for 32 px, UNLV, NOD and Tapuscorpus flat; holdout +0.176 (done 2026-10-31 18:25 EDT)
	- [x] Matched 32 px full run (full-a13r) started 15:32 in a 5 h, 16 GiB, no-swap scope; finished Result=success in 2 h 29 min, 9.7 GiB peak, held-out CER 5.42%; terminal result sent to Mechatron Prime (done 2026-10-31 18:10 EDT)
	- [x] When full-a17 ends: send Mechatron Prime its terminal result so the 18,000 s ceiling can be restored: finished normally, 16,500 steps in 5 h 10 min, 10.8 GiB peak; sent 14:12 (done 2026-10-31 14:12 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Scoring composed nothing: answer keys store about 3,500 accented letters decomposed, so each correct é, à, õ, ã cost two edits; normalize-page-text composes Latin letters canonically (4cf8d5a); Tesseract 16.92 -> 16.54, fa13-gt4w2 12.69 -> 12.25, full-a17 11.17 -> 10.80 (context: docs/plan_context/experiments.md) (done 2026-10-31 16:05 EDT)
- [x] [PLAN › Experiment program (SCS, 2026-10-23): keep the GPU and cores…] Narrow-box rule (eabcd61) drops real small digits where larger type sets the line height (3 of 14 lost digit lines real); keeping narrow boxes read as numbers restores 3 keyed digits but adds 7 false ones (page edges, gutters, show-through, specks) that confidence and size do not separate; historical +0.001 n.s.; not adopted, parked in a stash (context: docs/plan_context/experiments.md) (done 2026-11-01 09:30 EST)
