# Translating Page Animation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** While a page is waiting for its translation, the reader draws a sweeping light and a small pen pill over it, and swaps to the translated page smoothly when it arrives.

**Architecture:** A pure rule in `web/lib/readerTranslate.ts` decides per page whether to show the sign. A small `TranslatingOverlay` component (CSS animation only) sits over each page's box at every page call site. `ReaderImg` preloads a page's translated image before swapping to it and fades it in.

**Tech Stack:** Next.js (static export), React, Tailwind, node:test with tsx (`node --import tsx --test`).

**Spec:** `docs/superpowers/specs/2026-12-11-translating-page-animation-design.md`

## Global Constraints

- Web only: no file under `bff/` changes.
- Public repo: no private hosts, data or links.
- Animate `transform` and `opacity` only. Colour from `--accent` (`rgb(var(--accent) / a)`).
- `prefers-reduced-motion: reduce`: no motion. The pill stays still and the sweep isn't drawn.
- The overlay has `pointer-events: none` and never takes taps.
- Every new `tr()` string is in all eight `web/public/locales/*.json` files (`test/localeCoverage.test.ts`).
- Sizes: the pill is 52 × 26 px, 8 px from the page box's top right; sweep pass 3.2 s; pen stroke 2.6 s; swap fade 0.4 s.
- The plan's commands run from `web/` under `timeout`.

## Review Focus

1. A chapter whose translation stopped (`problem` set) while `pending > 0`: no overlay on any page (Task 1 test).
2. A page in `failed`: no overlay, ever (Task 1 test).
3. A downloaded (offline) chapter with translation on: no overlay (Task 3 source test).
4. A translated image that fails to load: the original stays on screen, no blank page (Task 4 test).
5. A change of address that isn't a translation swap (fit width, retry): shown at once as today, no preload delay (Task 4 test).

---

### Task 1: The rule for which pages show the sign

**Files:**
- Modify: `web/lib/readerTranslate.ts`
- Test: `web/test/readerTranslate.test.ts`

**Interfaces:**
- Produces: `export function pageTranslating(s: TranslateStatus | undefined, page: number, on: boolean): boolean`

- [ ] **Step 1: Write the failing test** (append to `test/readerTranslate.test.ts`, importing `pageTranslating`)

```ts
test('a page shows the translating sign only while its translation is still coming', () => {
  const waiting = st({ pages: { 1: 'a' }, failed: [3], pending: 2 });
  assert.equal(pageTranslating(waiting, 2, true), true, 'not done, chapter still queued');
  assert.equal(pageTranslating(waiting, 1, true), false, 'already translated');
  assert.equal(pageTranslating(waiting, 3, true), false, 'failed');
  assert.equal(pageTranslating(waiting, 2, false), false, 'translated pages off');
  assert.equal(pageTranslating(st({ pending: 2, problem: 'not enough memory' }), 2, true), false, 'the server stopped');
  assert.equal(pageTranslating(st({ pending: 0 }), 2, true), false, 'queue empty');
  assert.equal(pageTranslating(st({ available: false, pending: 2 }), 2, true), false, 'not offered');
  assert.equal(pageTranslating(undefined, 2, true), false, 'not asked yet');
});
```

- [ ] **Step 2: Run it and watch it fail**

Run: `timeout 120 node --import tsx --test test/readerTranslate.test.ts`
Expected: FAIL: `pageTranslating` is not exported.

- [ ] **Step 3: Implement `pageTranslating` in `web/lib/readerTranslate.ts`**

True only when `on`, `s.available`, `s.problem === null`, `s.pending > 0`, no `s.pages[page]` stamp and `page` not in `s.failed`. Add a doc comment naming the spec.

- [ ] **Step 4: Run it and watch it pass**

Run: `timeout 120 node --import tsx --test test/readerTranslate.test.ts`
Expected: PASS, every test in the file.

- [ ] **Step 5: Commit**

```bash
git add lib/readerTranslate.ts test/readerTranslate.test.ts
git commit -m "feat(reader): which pages show the translating sign"
```

### Task 2: The overlay

**Files:**
- Create: `web/components/TranslatingOverlay.tsx`
- Modify: `web/app/globals.css` (keyframes and the reduced-motion rule)
- Modify: `web/public/locales/{es,fr,de,pt-BR,ru,ja,zh,ar}.json`
- Test: `web/test/translatingOverlay.test.ts`

**Interfaces:**
- Produces: `export function TranslatingOverlay({ show }: { show: boolean }): JSX.Element`. It renders an absolutely positioned layer (`inset: 0`) over its nearest positioned parent. It is always mounted and fades with `opacity` 0.4 s, so it can fade out when `show` turns false.

- [ ] **Step 1: Write the failing test** (source-text checks, as the repo's other component tests do)

```ts
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'fs';
import { join } from 'path';
const read = (p: string) => readFileSync(join(__dirname, '..', p), 'utf8');

test('the translating overlay never takes taps, speaks its label and follows the accent', () => {
  const c = read('components/TranslatingOverlay.tsx');
  assert.match(c, /pointer-events-none|pointerEvents: 'none'/);
  assert.match(c, /tr\('Translating this page'\)/);
  assert.match(c, /data-translating-page/);
  const css = read('app/globals.css');
  assert.match(css, /@keyframes tl-sweep/);
  assert.match(css, /@keyframes tl-pen/);
  assert.match(css, /@keyframes tl-ink/);
  assert.match(css, /rgb\(var\(--accent\)/);
  // Reduced motion: no sweep, no moving pen.
  assert.match(css, /prefers-reduced-motion: reduce\)[^}]*\.tl-sweep[^}]*display: none/s);
});
```

- [ ] **Step 2: Run it and watch it fail**

Run: `timeout 120 node --import tsx --test test/translatingOverlay.test.ts`
Expected: FAIL: no such file `components/TranslatingOverlay.tsx`.

- [ ] **Step 3: Write the component, the CSS and the strings**

- The layer carries `data-translating-page` and `aria-hidden` except for the pill. The pill's pen `<svg>` has `role="img"` and `aria-label={tr('Translating this page')}`.
- **Sweep (`.tl-sweep`):** a band 40% of the box tall, gradient `transparent → rgb(var(--accent) / .22) 80% → rgb(var(--accent) / .9) 98% → transparent`. It runs `tl-sweep` 3.2 s linear infinite, from `translateY(-40%)` to `translateY(260%)`. The layer clips it (`overflow: hidden`).
- **Pill:** 52 × 26 px, `top: 8px; right: 8px`, `rgba(13,13,18,.88)`, fully rounded. Inside it:
  - a 44 × 16 ink path, stroke `rgb(var(--accent))` lightened, 2 px, `stroke-dasharray: 60`, drawn by `tl-ink` 2.6 s;
  - a 14 px pen moved by `tl-pen` 2.6 s along the line (`translate` 0 → 25 px with a small rotate wobble).
- **Reduced motion:** `.tl-sweep { display: none }` and `.tl-pen, .tl-ink { animation: none }`. The ink then shows drawn and still.
- **Strings:** add `"Translating this page"` to every locale file:
  - es: `Traduciendo esta página`
  - fr: `Traduction de cette page`
  - de: `Diese Seite wird übersetzt`
  - pt-BR: `Traduzindo esta página`
  - ru: `Страница переводится`
  - ja: `このページを翻訳中`
  - zh: `正在翻译此页`
  - ar: `جارٍ ترجمة هذه الصفحة`

- [ ] **Step 4: Run the tests and watch them pass**

Run: `timeout 120 node --import tsx --test test/translatingOverlay.test.ts test/localeCoverage.test.ts test/sourceStrings.test.ts`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add components/TranslatingOverlay.tsx app/globals.css public/locales test/translatingOverlay.test.ts
git commit -m "feat(reader): the translating overlay, a sweep and a pen pill"
```

### Task 3: Put the overlay on every page

**Files:**
- Modify: `web/components/ReaderPage.tsx` (`ReaderPageRow`, `SlideRegion`, `SlidePending`, `SlideTurned`, `SlideTurnedPair`: a `translating?: boolean` prop each)
- Modify: `web/app/reader/page.tsx` (compute and pass it at each page call site, including the bare `ReaderImg` of an ordinary paged page)
- Test: `web/test/readerTranslate.test.ts`

**Interfaces:**
- Consumes: `pageTranslating` (Task 1), `TranslatingOverlay` (Task 2).
- Produces: `translating?: boolean` on the components above. In the reader, `const trPage = (ch: Chapter, n: number) => pageTranslating(trStatus[ch.id], n, trOn && !ch.offline)`.

- [ ] **Step 1: Write the failing test**

```ts
test('every page the reader draws can carry the translating sign, and a downloaded chapter never does', () => {
  const page = read('app/reader/page.tsx');
  assert.match(page, /pageTranslating\(trStatus\[[^\]]+\], [^,]+, trOn && !\w+\.offline\)/);
  const row = read('components/ReaderPage.tsx');
  for (const name of ['ReaderPageRow', 'SlideRegion', 'SlidePending', 'SlideTurned', 'SlideTurnedPair']) {
    const body = row.slice(row.indexOf(`function ${name}`));
    assert.match(body.slice(0, 4000), /translating/, `${name} takes the prop`);
  }
  assert.equal((row.match(/<TranslatingOverlay /g) ?? []).length >= 5, true, 'drawn in each');
  // The ordinary paged page (the bare ReaderImg) gets the overlay too.
  assert.match(page, /<TranslatingOverlay /);
});
```

- [ ] **Step 2: Run it and watch it fail**

Run: `timeout 120 node --import tsx --test test/readerTranslate.test.ts`
Expected: FAIL on the first assertion.

- [ ] **Step 3: Wire it in**

- Each component draws `<TranslatingOverlay show={!!translating} />` inside the box that holds its page image. Give that box `relative` where it isn't already, so the overlay covers exactly the drawn page (crop and wide-page halves included).
- The ordinary paged page at the bare `ReaderImg` (search `byte for byte as before`) gets a wrapper box. Its classes must keep today's size in both fits (`max-h-full object-contain`, and `widthOnly`). Use the same box shape as the `p.missing` branch just above it, and always mount it, so turning the overlay on or off never remounts the image.
- Pass `translating={trPage(chapters[p.ci], p.number)}` (or that call site's own chapter) at every call site.

- [ ] **Step 4: Run the tests and the type check**

Run: `timeout 120 node --import tsx --test test/readerTranslate.test.ts test/readerPagedScroll.test.ts`, then `timeout 300 npx tsc --noEmit`
Expected: PASS, and no type errors.

- [ ] **Step 5: Commit**

```bash
git add components/ReaderPage.tsx app/reader/page.tsx test/readerTranslate.test.ts
git commit -m "feat(reader): show the translating sign on each page still waiting"
```

### Task 4: A smooth swap to the translated page

**Files:**
- Modify: `web/lib/readerTranslate.ts`
- Modify: `web/components/ReaderPage.tsx` (`ReaderImg`)
- Test: `web/test/readerTranslate.test.ts`

**Interfaces:**
- Produces: `export function isTranslationSwap(prev: string, next: string): boolean`. True when `next` is `prev` with `tl` and `tv` added, the only case that preloads.

- [ ] **Step 1: Write the failing test**

```ts
test('only the swap to a translated page waits for the new image; any other change of address is at once', () => {
  assert.equal(isTranslationSwap('/img/books/b_1/page/3', '/img/books/b_1/page/3?tl=en&tv=17'), true);
  assert.equal(isTranslationSwap('/img/books/b_1/page/3?fit=1080', '/img/books/b_1/page/3?fit=1080&tl=en&tv=17'), true);
  assert.equal(isTranslationSwap('/img/books/b_1/page/3?fit=1080', '/img/books/b_1/page/3?fit=1440'), false, 'fit width');
  assert.equal(isTranslationSwap('/img/books/b_1/page/3', '/img/books/b_1/page/4?tl=en&tv=17'), false, 'another page');
  const img = read('components/ReaderPage.tsx');
  const body = img.slice(img.indexOf('export function ReaderImg'));
  assert.match(body, /isTranslationSwap\(/);
  // A translated image that fails to load keeps the original on screen.
  assert.match(body, /onerror|onError/);
});
```

- [ ] **Step 2: Run it and watch it fail**

Run: `timeout 120 node --import tsx --test test/readerTranslate.test.ts`
Expected: FAIL: `isTranslationSwap` is not exported.

- [ ] **Step 3: Implement**

- `isTranslationSwap` compares `next` with `translatedSrc(prev, lang, stamp)` for the `tl`/`tv` values it carries. Parse with `URL` against a dummy base.
- In `ReaderImg`, when `src` changes and `isTranslationSwap(old, new)`, keep the old address on the `<img>`. Load the new one with `new Image()` plus `decode()`. On success, swap and play a 0.4 s opacity fade-in from 0.4 to 1 (a CSS class `tl-swap`, none under reduced motion). On failure, keep the old address. Any other change goes through as today.
- Ruling for the record: the spec says "cross-fade". A two-image cross-fade needs a positioned box around every image, so this plan uses preload, swap and a short fade-in. The overlay fading out at the same time gives the same effect. Show the owner on live (Task 5).

- [ ] **Step 4: Run all web unit tests and the type check**

Run: `timeout 600 npm test`, then `timeout 300 npx tsc --noEmit`
Expected: every test passes, and no type errors.

- [ ] **Step 5: Commit**

```bash
git add lib/readerTranslate.ts components/ReaderPage.tsx app/globals.css test/readerTranslate.test.ts
git commit -m "feat(reader): wait for a translated page to load, then fade it in"
```

### Task 5: Build, and the owner's look

- [ ] **Step 1:** `timeout 900 npm run build` in `web/` (static export). Expected: builds with no errors. Send The-Boss "heavy: uchiyomi web build, ~5 min" first and wait for the go.
- [ ] **Step 2:** Open the PR to `homebase-nightly` and send The-Boss "ready: PR n". After it lands and is deployed (live: on The-Boss's go), the owner checks:
  - one chapter while it translates on the phone, in page-by-page mode and in the scrolling column;
  - that the sign is on untranslated pages only;
  - that the swap looks smooth.

  The browser walk with the real engine (`test/e2e/walkTranslate.mjs`) isn't run. Its pages would be private, and the owner's look covers what it would show.
