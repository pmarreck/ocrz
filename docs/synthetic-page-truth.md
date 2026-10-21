# Synthetic page truth format (`ocrz-page-truth`, version 1)

`src/synth/page.zig` composes synthetic pages and records exact ground truth
for them; `ocrz-synth-pages` writes each page as `ID.pgm` plus `ID.json` in
this format, and `gt/ID.txt` with every line's text in reading order (one line
of text per printed line) for `tools/score-pages`. `page.encodeTruth` and
`page.decodeTruth` write and read it; a test checks that
`decode(encode(x)) == x` and `encode(decode(y)) == y`.

Coordinates are image pixels, origin top left, y downward. A pixel's center
is at its integer coordinates.

## Top level

| Field | Meaning |
|---|---|
| `format` | Always `"ocrz-page-truth"`; readers reject anything else. |
| `version` | `1`; readers reject other versions. |
| `width`, `height` | Page size in pixels. |
| `body_size` | Body text pixel height (font ascent to descent). |
| `columns` | Body column boxes, left to right (after damage: their warped bounding boxes, clamped to the page). |
| `lines` | Every printed line, in reading order. |
| `start`, `end` | Source span set on the page: `{paragraph, word, byte}`, start inclusive, end exclusive. `byte` is nonzero when the page ends inside a hyphenated word; the next page starts at `end`. |
| `font` | File name of the body font (empty when the generator did not record it). |
| `monospace` | Whether the body face is monospaced ('i' and 'm' advance alike). |
| `damage` | Page-level damage applied (all zero or false on an undamaged page): `skew` (radians, positive when lines descend to the right), `curl` (pixels of binding curvature at the bound edge; negative when the bound edge is on the left), `crease`, `stains` (count), `lighting`, `shadow`, `show_through` (strength), `blur` (sigma), `noise` (sigma). |

## Lines

| Field | Meaning |
|---|---|
| `order` | Reading-order index, a permutation of 0..n-1 (equal to the array position). Order: header items left to right, body columns left to right and each top to bottom, footer items left to right. |
| `role` | `body`, `heading`, `header` (running head), `footer` (running foot) or `page_number`. |
| `column` | Index into `columns`, or `null` for header, footer and page-number lines. |
| `paragraph` | Index of the source paragraph (stable across pages of one source), or `null` for header, footer and page-number lines. A heading is its own paragraph. |
| `end` | `continues` when the paragraph goes on after this line (on the next line, column or page), `ends` when it ends here. |
| `hyphen` | The line-end hyphen: `none`; `soft`, inserted by the composer to break a word (a dehyphenator removes it and joins the word); `hard`, a hyphen of the source text that fell at the line end (keep it and join without a space, as in `well-` / `known`). A line that ends its paragraph always has `none`. |
| `box` | `{x, y, width, height}`: on an undamaged page, the tight box of the line's ink (every pixel darker than paper). After geometric damage, the bounding box of where that ink can land (at most a pixel or two larger than the ink). |
| `baseline` | Five points evenly spaced across the line's ink width, on the baseline; mapped through skew and curvature like the pixels. |
| `outline` | Ten points around the ink: five along the top edge left to right, then five along the bottom edge right to left (pixel centers). A rectangle on an undamaged page; mapped point by point through skew and curvature. To bring a line into another frame (a deskewed page, say), map the outline and box the result: re-boxing `box` would grow it, since `box` already encloses the slanted line. |
| `text` | The text as printed, single-spaced, including a soft hyphen. |

Rejoining the body text: within a paragraph, a `soft` line end drops the
trailing `-` and joins, `hard` joins keeping it, `none` adds a space. This
reproduces the source span exactly (tested).

## Damage and the truth

Only geometric damage (skew, curvature) changes the truth: boxes, baselines,
outlines and columns are mapped through the same transform as the pixels, and the
warp is halved until every line stays on the page. Every other damage (show-
through of a mirrored, blurred other page; coffee and water stains spanning
several lines; a crease; aging; uneven lighting; edge shadows; blur; noise)
changes pixels only. Nothing in version 1 destroys text, so no line is marked
illegible.
