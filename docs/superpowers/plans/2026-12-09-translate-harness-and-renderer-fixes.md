# Translate harness (A) and renderer fixes (B) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status: done 2026-12-09, landed in PR 5 (`d5784c6b`).** Task 9's measurement led to three changes, recorded under
Task 10 below.

**Goal:** Measure translated-page drawing on real pages from a script in the repo, and fix the five root causes that
leave bubbles blank, text microscopic, or art wiped, on the path used when no vision helper is configured.

**Architecture:** `renderPage` gains an optional per-group report; a harness script runs OCR, grouping and drawing over
a folder of pages and summarises the reports into the baseline table. Each renderer fix lands with a synthetic-shape
test in `bff/test/translateRender.test.ts` that reproduces its root cause, then a harness before/after run.

**Tech Stack:** TypeScript (Node 26, `node --test` via tsx), sharp/Pango, PaddleOCR ONNX (the engine pack).

**Spec:** `docs/superpowers/plans/2026-12-08-translated-page-rendering.md` (the assessment): "Baseline", "Root causes",
workstreams A and B, "Acceptance".

## Global Constraints

- The repository is public: no private hosts, addresses, domains, keys or network detail anywhere; no copyrighted
  pages in the repo. Test images are synthetic SVG drawn in the tests.
- No new runtime dependency. A bundled test font must be OFL and carry its licence file.
- `RENDER_VERSION` goes from 2 to 3 once, in the last renderer task.
- Tests run with `node --import tsx --test --test-concurrency=1 <files>` from `bff/`.
- Japanese pages are the target; other languages must not regress (the existing tests hold that).

## Review Focus

1. A page with no bubbles at all, or every region empty: the copy is byte-for-byte what it was (existing test) and the
   report is empty.
2. A dark bubble (white text on black): the fixes must not treat its letters as "letter insides" and refuse it.
3. A bubble whose OCR boxes all sit at its edge (a long tail): the room anchored on the boxes must stay inside the mask.
4. Webtoon strips (very tall pages): the size floor is relative to the page and must not become enormous on a
   20,000 px strip.
5. Two real bubbles that touch: tighter merging must not split one bubble's columns into two groups.

---

### Task 1: Per-group render report (A)

**Files:**
- Modify: `bff/src/lib/translate/render.ts`
- Test: `bff/test/translateRender.test.ts`

**Interfaces:**
- Produces:
  ```ts
  export type GroupOutcome = 'fit' | 'scaled' | 'painted-no-text' | 'sfx-skip';
  export interface GroupReport {
    n: number;                       // regions in the group
    source: string;                  // sources joined with '|'
    text: string;                    // what was drawn (joined translations)
    letter: number;
    dark: boolean;
    outcome: GroupOutcome;
    mask: { bounds: Region['box']; centroidInside: boolean } | null;
    paint: Region['box'] | null;     // bounds of what was painted, null when nothing was
    room: [number, number] | null;   // text room w × h
    size: number | null;             // lettering size chosen
    glyphPx: number | null;          // size actually drawn: size, or size × shrink when scaled
    textRect: Region['box'] | null;
  }
  export async function renderPage(bytes: Buffer, regions: Region[], lang: string, fontDir: string,
    report?: GroupReport[]): Promise<{ buffer: Buffer; contentType: string }>;
  ```
  The existing three-argument callers are unchanged.

- [ ] **Step 1: Write the failing tests**
  - `the report says what happened to each group`: the existing closed-bubble page with `region()` → one report,
    `outcome` `'fit'`, `mask.centroidInside` true, `paint` non-null, `glyphPx === size`.
  - `the report records a skipped sound effect`: the sound-effect page with source `ドン!` → one report,
    `outcome` `'sfx-skip'`, `paint` null.
  - `no report entries for regions with nothing to say`: `region({ text: '  ' })` → `report.length === 0`.
- [ ] **Step 2: Run them, expect FAIL** (`report` stays empty).
- [ ] **Step 3: Implement.** One entry per group in drawing order, filled where the outcome is decided (mirrors the
  harness patch kept in the assessment's scratch: `preW` from the unscaled render gives `glyphPx` when scaled).
- [ ] **Step 4: Run `test/translateRender.test.ts`, expect PASS** (apart from the two known font tests until Task 3).
- [ ] **Step 5: Commit** `translate: renderPage can report what it did with each group`.

### Task 2: Harness script and summary (A)

**Files:**
- Create: `bff/scripts/translate-harness.ts` (CLI), `bff/scripts/translateHarnessSummary.ts` (pure summary)
- Modify: `bff/src/lib/translate/ocrWorker.ts` (report lines dropped under `MIN_SCORE`)
- Test: `bff/test/translateHarnessSummary.test.ts`

**Interfaces:**
- Consumes: `renderPage(..., report)` from Task 1; `init`, `readPage` from `ocrWorker.ts`; `bubblesOf` from `bubbles.ts`.
- Produces:
  ```ts
  // ocrWorker.ts: readPage keeps its return shape and adds `dropped`
  export async function readPage(bytes: Buffer, lang: string):
    Promise<{ lines: OcrLine[]; width: number; height: number; dropped: { text: string; score: number }[] }>;
  // translateHarnessSummary.ts
  export interface PageRecord { page: string; width: number; height: number; ms: number;
    dropped: { text: string; score: number }[]; groups: GroupReport[] }
  export interface Summary { pages: number; groups: number; blankOrTiny: number; glyphP10: number | null;
    glyphMedian: number | null; paintedNoText: number; under12: number; centroidOutside: number; sfxSkip: number;
    droppedLong: number }
  export function summarize(records: PageRecord[]): Summary;
  export function summaryTable(s: Summary): string;   // markdown, rows as in the assessment's Baseline table
  ```
  Definitions (match the assessment): `groups` counts every outcome; `blankOrTiny` = `painted-no-text` plus drawn groups
  with `glyphPx < 12`; `under12` = drawn groups with `glyphPx < 12`; `droppedLong` = dropped lines of 2+ characters;
  p10 and median over `glyphPx` of drawn groups, by index `floor(n/10)` and `floor(n/2)` of the sorted list.
- CLI: `node --import tsx scripts/translate-harness.ts --pack <engine pack dir> --pages <dir> --out <dir>
  [--lang ja] [--from N] [--to N]`. Writes `<page>.en.jpg` and `<page>.json` (a `PageRecord`) per page, then
  `summary.json` and prints `summaryTable`. Translations are deterministic placeholder English of about 2.6 times the
  source's character count (the assessment harness's word list), so runs compare drawing, not the model.
  It reads no environment secrets, contacts nothing, and refuses to write inside `--pages`.

- [ ] **Step 1: Write the failing tests** for `summarize` over a hand-built list: two pages, outcomes
  fit(glyph 20), scaled(glyph 6), painted-no-text, sfx-skip, one mask with `centroidInside: false`, dropped
  `['MIM' 0.4, 'a' 0.3]` → `{ groups: 4, blankOrTiny: 2, under12: 1, paintedNoText: 1, sfxSkip: 1,
  centroidOutside: 1, droppedLong: 1, glyphP10: 6, glyphMedian: 20 }`; and `summarize([])` → zeros and nulls.
  For `readPage`, no unit test (it needs the pack); the type change is checked by tsc.
- [ ] **Step 2: Run, expect FAIL** (module missing).
- [ ] **Step 3: Implement** the summary, the `dropped` list in `readTile`/`readPage` (tile duplicates removed the same
  way as lines), and the CLI.
- [ ] **Step 4: Run the new test and `npx tsc -p tsconfig.json --noEmit`, expect PASS.**
- [ ] **Step 5: Controller check, not the implementer:** run the harness in `node:26-alpine3.25` with the pinned pack on
  the Black Jack vol. 1 and OpenMantra sets kept outside the repo; the summary must reproduce the assessment's Baseline
  table within ±2 per row on `0d457865`'s renderer (same OCR, same drawing). Record the table in the assessment.
- [ ] **Step 6: Commit** `translate: a harness that measures drawing over a folder of pages`.
- **Done 2026-12-09** (`d8d59ddc`, `30aee88a` on branch `translate-harness`). Docker run on 75f37945's renderer:
  Black Jack matches the baseline on every row (1,142 groups; 23 painted with no text; 29 under 12 px; p10/median
  21/29; 7 centroids outside; 64 `sfx-skip`; 58 dropped). OpenMantra matches on groups (1,438), painted-no-text (29),
  centroids (8), `sfx-skip` (50) and dropped (35); its sizes differ (71 under 12 px, p10/median 13/18, against 62 and
  14/21) because the assessment drew OpenMantra's reference English and the harness draws placeholder English. The
  harness numbers are the B baseline: 52 and 100 blank-or-tiny groups (all sources).

### Task 3: Font-independent render tests (B)

**Files:**
- Create: `bff/test/fixtures/fonts/ComicNeue-Bold.ttf`, `bff/test/fixtures/fonts/OFL.txt`
- Modify: `bff/test/translateRender.test.ts`

**Interfaces:** none new. Tests that measure drawn ink pass `FIXTURE_FONTS` (that folder) instead of `NO_FONTS`.

- [ ] **Step 1:** Take `ComicNeue-Bold.ttf` byte-for-byte from the engine pack the repo pins (`pin.ts` / the pack
  workflow name the source); record its SHA-256 in a comment next to `FIXTURE_FONTS`, plus the OFL text.
- [ ] **Step 2:** Switch "padded large lettering does not force English into a scaled strip" and "ordinary words stay
  whole when they fit at a readable size" (and every other test asserting measured sizes or wrap modes) to
  `FIXTURE_FONTS`; re-derive any expected number only from a run with the fixture font, and keep each test's meaning.
- [ ] **Step 3:** Run `test/translateRender.test.ts` on the Mac and (controller) in `node:26-alpine3.25`: all pass in
  both, with the same numbers.
- [ ] **Step 4: Commit** `translate: render tests draw with a bundled font, so they measure the same everywhere`.

### Task 4: Choose the room before painting (B, cause 3)

**Files:** Modify `bff/src/lib/translate/render.ts`; Test `bff/test/translateRender.test.ts`.

- [ ] **Step 1: Failing test** `a bubble with no room for text is left as drawn`: a closed bubble 14 px tall around a
  region whose rooms are all under 8 px → output pixels equal the input's inside the bubble (ink count unchanged), and
  the report's outcome is the new `'no-room'`, with `paint: null`.
- [ ] **Step 2: Run, expect FAIL** (the bubble is painted blank).
- [ ] **Step 3: Implement:** compute `areas` and `chosen` first; push the paint composite only when `chosen` exists.
  Add `'no-room'` to `GroupOutcome`. The bubble keeps its original lettering, so `summarize` counts it in a new
  `Summary.noRoom` field, not in `blankOrTiny` (add it, with a test case). `'painted-no-text'` can no longer happen.
- [ ] **Step 4: Run, expect PASS. Step 5: Commit** `translate: never paint a bubble that gets no text`.

### Task 5: Reject shapes that are not bubbles (B, cause 1)

**Files:** Modify `render.ts` (`maskIn`, `bubbleMask`); Test `translateRender.test.ts`.

Each sub-case gets its own test on a synthetic page and its own rule; the mask falls back to `null` (the caption path)
when rejected.

- [ ] **Step 1: Failing tests**
  - `letters with a dark outline are not bubbles`: white glyph-shaped blobs (each about the region's letter size) with
    a black outline on a mid-grey panel, region box over them → no group paints a mask; the report's `mask` is null.
    Rule: a mask whose area is under 4 × `letter²`, or whose bounds are smaller than the region box, is rejected.
  - `a seed outside the text does not start the fill`: a white face-shaped area inside a region box stretched past the
    text column (box 3 times the column's width) → the face's pixels are unchanged. Rule: seeds come only from the
    region's `contentBox` lines when present (add an optional `lines?: Region['box'][]` to `Region`, filled by
    `pages.ts` from the bubble's OCR line boxes), else the inset box as today.
  - `a white panel with no outline is not a bubble`: text on a white panel area that is 40% of the page → no mask.
    Rule: a mask over 25% of the page area is rejected.
  - Keep: `a light panel closed off by the art is not a bubble` and every existing mask test passing.
- [ ] **Step 2: Run, expect FAIL. Step 3: Implement the three rules in `maskIn`.** Thread `lines` from
  `translatePage` (`bubbles.ts` already keeps `lines`) into `Region`; stored translations without it keep today's seed.
- [ ] **Step 4: Run, expect PASS. Step 5: Commit** `translate: refuse letter insides, panels and stray seeds as bubbles`.

### Task 6: Rooms anchored on the text, not the centroid (B, cause 2)

**Files:** Modify `render.ts` (`innerRect`, `centredRect`, the area list); Test `translateRender.test.ts`.

**Interfaces:** `function textRooms(m: Mask, anchor: Region['box']): Region['box'][]` — candidate rooms grown outward
from `anchor` (the union of the group's region boxes, clipped to the mask's bounds) while every pixel stays inside the
mask, at aspect 1, 1.5 and the bubble's own; the centroid rooms stay as further candidates.

- [ ] **Step 1: Failing test** `a crescent-shaped bubble gets a room over its text`: a C-shaped closed bubble whose
  centroid lies outside the shape, text column inside one arm → outcome `'fit'`, room at least 60% of the column's
  height, and `mask.centroidInside` false in the report.
- [ ] **Step 2: Run, expect FAIL** (zero room). **Step 3: Implement `textRooms`** and add its rooms ahead of the
  centroid ones in the candidate list; the existing choice rule picks among them.
- [ ] **Step 4: Run, expect PASS. Step 5: Commit** `translate: grow the text room from the text, not the shape's middle`.

### Task 7: Grouping going in (B, cause 5)

**Files:** Modify `bff/src/lib/translate/bubbles.ts`, `render.ts` (group overlap); Tests `bff/test/translateText.test.ts`
(bubbles) and `translateRender.test.ts`.

- [ ] **Step 1: Failing tests**
  - `bubblesOf`: on `ja`, a line of only ASCII letters with score under 0.7 is dropped before grouping (`MIM` 0.51 next
    to a Japanese column does not join it); the same line at 0.95 is kept.
  - `bubblesOf`: two columns 0.5 × thickness apart in one bubble stay one group; two bubbles whose columns are
    0.85 × thickness apart become two when the gap is wider than the median gap between columns of either group
    (rule: pad = 0.6 × thickness, then merge only boxes whose gap is under 1.5 × that group's median column gap).
  - `renderPage`: a small bubble whose bounds lie inside a big bubble's bounds but whose mask does not overlap it
    stays its own group (rule: groups merge on mask-pixel overlap over 50% of the smaller mask, not on bounds).
- [ ] **Step 2: Run, expect FAIL. Step 3: Implement. Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `translate: keep Latin noise out of Japanese bubbles and stop merging neighbours`.

### Task 8: Size floor (B, cause 4)

**Files:** Modify `render.ts` (`chooseTextFit`, `fitText`, the area loop); Test `translateRender.test.ts`.

**Interfaces:** `export function sizeFloor(pageW: number, pageH: number): number` — `max(12, round(0.0075 × min(pageW, pageH) × 2))`, i.e. 0.75% of twice the short side (21 px on a 1414 × 2000 page, 12
on small pages; a webtoon strip's width sets it, not its length). **Owner approved 21 px on a standard page, 2026-12-09.**

- [ ] **Step 1: Failing tests**
  - `text is never drawn under the size floor`: a long translation in a small bubble → the report's `glyphPx >=
    sizeFloor(W, H)`.
  - `text that cannot fit at the floor gets a box over its source`: same case → the drawn text sits in a rounded box
    covering the source text's box (grown as the caption path does), at the floor size; outcome `'boxed'`.
  - `sizeFloor` values: 1414 × 2000 → 21; 400 × 300 → 12; 800 × 20000 → 12.
- [ ] **Step 2: Run, expect FAIL. Step 3: Implement:** `fitText` never resizes below the floor; when no room fits at the
  floor, use the caption path's rounded box over the group's text boxes, enlarged until the text fits at the floor (cap
  at the panel-free page area; past that, draw at the floor anyway and record `'boxed'`).
- [ ] **Step 4: Run, expect PASS. Step 5: Commit** `translate: a readable size floor, with a box when the bubble is too small`.

### Task 9: Bump the render version and measure

- [ ] **Step 1:** `RENDER_VERSION = 3`, with the existing comment updated. Run the full translate test files.
- [ ] **Step 2 (controller):** harness on both sets with the new renderer; compare with Task 2's table against the
  assessment's Acceptance: no dialogue group painted without text; nothing under the floor; p10 drawn size not lower;
  `fit` outcomes down by no more than 1%. Look at every page that changed outcome on Black Jack.
- [ ] **Step 3: Commit** `translate: redraw cached pages with the fixed renderer (RENDER_VERSION 3)`, then a PR into
  `homebase-nightly`.

### Task 10: Boxes stop at their neighbours (added after Task 9's measurement)

Task 9's harness run and a review by eye of every changed Black Jack group found three things, all fixed in PR 5:

- **Task 5's minimum bubble area of 4 x `letter²` refused small real bubbles** holding a short line ("あれ？", "えっ"),
  which were then left untranslated as sound effects (OpenMantra: 151 against 50 before). The minimum is now one
  `letter²`; a letter's counter is still refused by the check that a bubble is at least as large as the text box
  around it (test: 回 drawn on the art, which fails with both guards removed).
- **The boxed fallback grew over neighbouring bubbles, signs and faces**, and a later box could paint over an earlier
  group's text. Owner's choice: grow, but never over another group. Each side grows on its own, halving its step down
  to 1 px before it stops for good at another group's source text or bubble, text or paint already drawn, the page
  edge or the quarter-page cap. The source is always covered. A box fits only with whole words; if none does, the text
  is drawn at the floor and overflows, never left untranslated.
- **Boxed text was then always at exactly the floor**; in the box growth settles on, the text now gets the normal size
  search (never under the floor), without changing the box.

Final harness numbers and the known limits are in PR 5's description.
