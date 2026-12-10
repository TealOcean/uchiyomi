# Caption lettering (workstream E): design

Source: `docs/superpowers/plans/2026-12-08-translated-page-rendering.md`, workstream E, "Scope" and "Target design
for stylized captions" (step 5, Draw). The owner said to go ahead and leave the calls to the builder (2026-12-09);
every call below not marked "owner" is the builder's, with its reason.

## Intent

On pages the page-vision helper read (workstream D), captions on the art are cleaned with a patch, then the English
goes in a plain box over the art. Bubbles get English set with Pango through sharp, which wraps only into rectangles
and can't draw outlines. E draws the English the way the source was lettered:

- a caption stays on the art in its source's colours, white with a black outline staying white with a black outline,
  at its source's size and tilt;
- dialogue fills its bubble's shape.

## Goals

1. **Captions with a cleanup patch** are drawn on the art, with no box:
   - **Colours:** fill and outline from the helper's `fill` and `outline`. A caption with no outline gets one, in the
     colour opposite its fill's lightness.
   - **Outline width:** in proportion to the size, max(2, round(0.12 × size)), drawn under the fill.
   - **Size:** from the source lettering, with the size floor (B) applying.
   - **Tilt:** the helper's `tilt` is kept.
   - **Area:** a vertical source caption is widened into horizontal English across free space beside it. Free means
     inside the page, and clear of every other region's box and of the other captions' drawn text.
2. **Bubbles:** the English is laid out in the bubble's shape mask with koharu's rules:
   - every line count is tried, and the cheapest fit wins;
   - lines are balanced and centred;
   - the size shrinks to at most half the starting size and grows to the largest that fits, capped at 1.5× the source
     size;
   - a word is hyphenated only when that makes the text at least 10% larger.

   Text colour is the helper's `fill` when it differs clearly from the bubble's background; otherwise it is black or
   white by the background, as today. An outline is drawn only when the source had one.
3. **One text engine for helper pages: `@napi-rs/canvas` (Skia)** (owner, 2026-12-08). Sharp stays for decoding,
   compositing and output.
   - The fallbacks are drawn with canvas too: today's plain caption box, used for a caption without a patch, a caption
     whose English fits nowhere at the floor, and a bubble whose shape holds the English nowhere.
   - `renderVisionPage` stops handing text to `renderPage`.
4. **`RENDER_VERSION` 5** (4 went to the bubble text-block erase, PR 13): cached copies are redrawn. The translations themselves are kept.

## Non-goals

- **The OCR mode stays on Pango** (`renderPage`, used when no helper is configured). Its three-character
  sound-effect rule stays with it. It leaves when that mode is retired. Builder's call: E's risk stays on helper
  pages, which are the only ones the owner reads now.
- **Sound effects are untouched,** as in D.
- **No face detection.** Captions are widened only across free space, as defined above. Covering a face in the art
  next to a caption is a known limit.
- **Vertical English** and **new target languages:** none. Arabic and CJK targets use canvas's shaping, checked once
  in the engine check.
- **F, the hand-labelled caption test set,** is deferred. Builder's call: the owner reads translated chapters by eye,
  and the regression tests below pin each rule.

## Constraints

- **The fork is public.** No private hosts, addresses, domains or keys, and every setting is configurable.
- **Pinning:** `@napi-rs/canvas` is pinned to an exact version and must load in `node:26-alpine3.25`, the bff image's
  base, on x64 and arm64. Fonts come from the existing font pack, registered with `GlobalFonts.registerFromPath`.
- **Tests:** they are font-independent, using the bundled fixture fonts, and they use synthetic pages only, so no
  copyrighted pages go in the repo.
- **The live uchiyomi container is off-limits** for inspection (owner rule). The engine check runs in a disposable
  local container from the same base image, and real-CPU timing comes from uchiyomi's logs after deploy.

## Approaches

1. **Chosen: canvas for helper pages only,** with a new lettering module, `bff/src/lib/translate/letter.ts`, for
   layout, colours and drawing. The OCR mode is untouched. It's the smallest change that delivers outlined captions
   and shape-filling bubbles.
2. **Canvas for both modes:** this gives one engine everywhere, as the 12-08 note intends. But it rewrites
   `renderPage`'s 600 lines of OCR-mode fitting for pages the owner no longer produces. Deferred until that mode is
   retired.
3. **Keep Pango and fake the outlines** by drawing the text several times with offsets. This was rejected: it still
   wraps only into rectangles, so bubbles don't improve, and the outlines come out jagged at large sizes.

## Design

### Engine check (first, before any other change)

In `node:26-alpine3.25`, on arm64 and on x64 (emulated), using `docker run --rm`:

1. install the pinned package;
2. register the pack fonts;
3. draw one outlined, tilted caption and one bubble, measuring both;
4. record load success, kerning, font fallback (a Noto glyph missing from Comic Neue), Arabic shaping, time and memory.

If the package doesn't load, stop and report.

The same check drew caption samples in candidate fonts; the owner chose the lettering font (below).

Run in `node:26-alpine3.25` (`node@sha256:86e5f875…`) on arm64 natively and on x64 emulated.

- **It works:** `@napi-rs/canvas` 1.2.1 loads on both, and installs at 27–31 MB. Output is pixel-identical on both.
- **Kerning:** applied (`AV` measures 103.5 px at 100 px, against 109 for the letters apart).
- **Arabic shaping:** works (84 px joined, against 109 for the letters apart).
- **Speed:** 44 ms a page (arm64), or 62 ms (x64 emulated), for 8 outlined, tilted lines.

Two findings shape the design:

1. **A fresh canvas's native memory is never released,** even after a forced GC. 150 fresh 1414×2000 canvases grow
   the process by about 11 MB a page, to 1.7 GB. One reused canvas stays flat. So the renderer draws on **pooled
   canvases**: one per page size, reused, cleared before each page. It never creates a canvas per page or per region.
   A test asserts that drawing many pages doesn't grow RSS beyond a bound.
2. **A CSS family list does not fall back per glyph.** `"Comic Neue", "Noto Sans"` draws a missing glyph exactly as
   `"Comic Neue"` alone does. So the renderer splits text into runs by which registered font covers each character:
   the primary font, then the pack's Noto fallbacks in order. It measures and draws each run with its own font.

**Lettering font: Takezo Condensed (OFL), for captions and dialogue alike** (owner, 2026-12-09). The owner chose it
after side-by-side samples against Bangers, Takezo and Takezo Bold. The community's standard, CC Wild Words, is
commercial, and Anime Ace may not be redistributed, so neither can ship in this public repo. Takezo is the closest
open match to that look.
- It covers Latin and Cyrillic. Other scripts fall back per character to the pack's Noto fonts.
- It is 33 KB and isn't on google/fonts, so it ships in the repo itself (`bff/fonts/TakezoCondensed.otf` with
  `OFL-Takezo.txt`, SHA-256 `ba0365db…3531`), not in the engine pack. Both images copy `bff/fonts/`.

**Font settings** (owner, 2026-12-09): `TRANSLATE_FONT_DIALOGUE` and `TRANSLATE_FONT_CAPTION`, each a path to a font
file (TTF or OTF) on the server, such as a licensed CC Wild Words in a mounted folder. Neither is set by default, and
then Takezo Condensed is used. A set path that is missing or won't load is logged once and the default used, so
pages never fail over a font.

### `letter.ts` (new)

- **`layout(text, font, area, opts)`:** returns `{ size, lines, width, height, fits }`, using koharu's rules as listed
  in Goals.
  - `area` is a mask (a bubble's shape, shrunk by its inner margin) or a rectangle.
  - A line fits when its ink box lies inside the mask on every row it covers.
  - Line breaks are at spaces. A hyphenation candidate is used only under the 10% rule. CJK targets break between
    characters.
- **`drawLettering(ctx, layout, style, at, tilt)`:** draws `style.outline` first with `lineWidth` = 2 × outline width
  and round joins, then the fill. The text is rotated by `tilt` about its centre.
- **`captionStyle(vision)`:** returns `{ fill, outline }` from the helper's colours, with the defaults above.
- **`sourceSize(vision)`:** the lettering's size from the blocks. For vertical text it's the column width, for
  horizontal text the line height, taking the median over blocks.
- **`freeArea(region, others, W, H)`:** the caption's area. A vertical caption widens sideways about its centre,
  never past another region's box, an already drawn caption or the page. It grows until it is at least as wide as
  the English needs at the source size, or no wider space is free.
- **`captionBox(...)`:** today's plain caption box, drawn with canvas. It has the same look as `renderPage`'s: a
  rounded rectangle in the background colour, with text by luminance.

### `renderVisionPage` (changed)

- **Order:**
  1. erase the bubble lettering, as in D;
  2. paste the caption patches;
  3. draw on one canvas over the prepared page: bubbles, then captions in reading order, each claiming its drawn rect
     so later captions avoid it;
  4. draw the fallback boxes last.
- `GroupReport` entries are kept for every region drawn. A new outcome, `'art'`, marks captions drawn on the art.
- Pages with no helper regions still go to `renderPage`, unchanged.

## Tests (bff/test, synthetic, fixture fonts)

- **Layout:**
  - the line count with the cheapest fit wins;
  - a longer text shrinks, but never below half the start size or the floor;
  - growth is capped at 1.5× the source size;
  - hyphenation happens only at a ≥10% gain;
  - every line's ink lies inside an elliptical mask;
  - CJK text breaks between characters.
- **Captions:**
  - white-on-black outlined source → white fill and black outline pixels around the glyphs on the art, with no box
    drawn;
  - no outline in the source → an outline in the opposite tone;
  - a tilted source → the text's ink is rotated (the principal axis is within 2° of the tilt);
  - a vertical caption → horizontal English, wider than the source, and it never crosses a neighbouring region's
    box;
  - English too long for any free area at the floor → plain caption box;
  - a caption with no patch → plain caption box.
- **Bubbles:**
  - the English stays inside the shape;
  - its size is never below the floor;
  - a shape with no room → caption box;
  - a dark bubble → light text.
- **Unchanged:** pages without helper regions render byte-identically to before (the `renderPage` path), and sound
  effects are untouched.
- **Engine:** a package-load test that draws one glyph with a fixture font.

## Acceptance

- `bff` unit tests pass, along with the existing renderer tests.
- **On the builder's own renders** of the local benchmark pages, which never leave the builder's machine or get committed:
  - every caption with a patch is drawn on the art, in its source colours, with no box;
  - no bubble text leaves its shape;
  - the p10 drawn size doesn't drop against D.
- **The owner's read of a chapter after deploy**, with its translations cleared:
  - captions look lettered, not boxed;
  - dialogue fills the bubbles;
  - nothing is unreadable;
  - render times in the logs stay within today's.

## Left to the builder

- **`layout` internals:** the exact cost function and the hyphenation source (a small rule-based splitter, so no new
  dependency, unless the engine check shows canvas offers one).
