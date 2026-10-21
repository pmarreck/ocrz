# Synthetic pages with exact ground truth

Proposed by BDFN on 2026-10-21. Text rendered from known fonts has exact
labels. Damaging it the way real documents are damaged then gives training
and test data whose answer key is right by construction. The real-world sets
(BnL, NOD, private scans) stay the judge: a synthetic change is kept only if
it helps there (INTENT.md, synthetic ground truth).

The labels must stay exact through every transformation. Each generator
records what it put where (text, boxes, reading order, roles such as page
number or caption). Damage changes only pixels, never the labels, except
where the damage destroys text on purpose (a tear, a staple, a stain over a
word), which is recorded as "illegible" so it is not scored as a reading
error.

## Page structure (layout truth)

- One, two or three columns; column gaps of varying width; ragged and
  justified text.
- Italics, bold, small capitals, mixed sizes.
- Inline text in other alphabets (Greek, Cyrillic, Hebrew, Arabic), including
  right-to-left runs inside left-to-right lines (logical order recorded
  separately from visual order).
- Drop caps: a large initial letter with the first lines wrapping around it.
- Letterheads and display type.
- Page numbers in arabic and roman numerals, in headers and footers, as their
  own role.
- Tables of contents and indexes with dot leaders between entry and page
  number.
- Lined and graph paper backgrounds.

## Print processes

- Dot-matrix printers (ImageWriter and similar, 1970s-80s): dot grids, ribbon
  fade, uneven strike.
- Inkjet faults: banding, missing nozzles, satellite drops, feathering.
- Letterpress and offset as now (ink spread, erosion).

## Damage

- Ink bleed, smear, low contrast, inversion and partial inversion.
- Coffee stains, water damage, aged and yellowed paper.
- Show-through from the other side of the page, mirrored (its mirroring
  is a cue for filtering it out).
- Skew, off-center framing, binding curvature, creases and fold lines.
- A page torn in half and taped back imperfectly: offset halves, tape
  sheen and edges, a lost strip.
- Staples and staple holes.
- Shadows from scanners and from photographs of pages, uneven lighting.
- Smartphone photos of a sheet lying among real things (BDFN): desk or table
  items, pens and pencils crossing the page edge, a wooden counter, tile,
  fabric; perspective, lens distortion, a curled or creased sheet, mixed
  lighting and motion blur. Only the sheet carries text truth; everything
  around it is background the layout must ignore.
- Marks added by readers, in other colors: highlighter strokes of varying
  width, underlines, circles, arrows and handwritten callouts.

## Reader marks

Marks are drawn procedurally (BDFN, 2026-10-21): strokes along jittered
paths with pressure-varying width, a separate ink model per instrument
(ballpoint, felt-tip, fine-liner, fountain pen, pencil, highlighter,
marker), color and partial transparency, with every parameter drawn at random
so any number can be made. Realism is judged by BDFN in side-by-side reviews
against vetted reference images, and the code is refined from those notes. Handwritten callout text needs handwriting.
Options are handwriting fonts from the font inventory first, and a real
handwriting dataset only after its license is checked.

## Order of work

1. Page composer: columns, roles and reading order, with exact boxes, built
   on the existing line renderer and degradations. The learned line detector
   needs this too (docs/plan_context/learned-line-detection.md).
2. Page-level damage that crosses lines: stains, creases, tears, shadows,
   curvature, show-through, reader marks.
3. Print processes: dot-matrix and inkjet.
4. Structure: drop caps, tables of contents and indexes, page numbers, mixed
   scripts and RTL runs.

Each step ends with a measurement on real held-out pages or lines.

## Handwriting generators (BDFN, 2026-10-21)

BDFN suggested ScribbleSync, an app that generates new text in the
handwriting of the person whose samples trained it, and other AI handwriting
generators, as sources of handwritten text with exact labels: for reader
marks and callouts on printed pages now, and for handwriting recognition
later (in scope after printed text, INTENT.md). Not yet investigated: how
each tool is driven (batch or interactive), its output format, how much
variety its writers give, and its terms. Same caveat as all synthetic data:
generated handwriting is only as varied as the generator, so real
handwritten pages stay the judge. Each generator gets a ledger entry.
