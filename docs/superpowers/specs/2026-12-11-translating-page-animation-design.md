# Translating page animation: design

Approved by the owner, 2026-12-11. Small change: reader (web) only.

## Why

When translated pages are on, the reader shows the original page until the server has translated it, then swaps it
for the translated one. While you look at an untranslated page, nothing on it says a translation is coming: the only
sign is "Translating… 3/20" in the header, which hides while you read. The owner wants a fun sign on the page itself
that its translation is on the way. A progress figure isn't wanted.

## What it looks like (the owner's pick from four mockups: "scanner sweep" plus a small "ink pen")

- **Sweep:** a soft band of the accent colour slides from the top of the page to the bottom, over and over (about 3.2
  s a pass). It's a transparent gradient that ends in a brighter edge, so the art and the original lettering stay
  readable under it.
- **Pen pill:** a dark, rounded pill about 52 × 26 px, 8 px in from the page's top right corner. Inside it, a tiny pen
  scribbles a short line of ink that draws itself, about 2.6 s a stroke. It has no words.
- **Colour:** the app's accent (`--accent`), so it follows the theme colour chosen in Settings.
- **When the page is done:** the original stays on screen until the translated image has loaded. Then the two
  cross-fade (about 0.4 s) while the sweep and the pill fade out.

## When it shows

On a page when all of these hold:
- translated pages are on, and the server offers translation;
- the chapter is read online (not a downloaded chapter);
- the server's status for the chapter says `available`, `pending > 0` and `problem` is null;
- the page has no translation yet (no stamp in `pages`) and isn't in `failed`.

Otherwise it doesn't show. In particular it stops when the server stops (a `problem`) or the chapter's queue is empty,
so it can never run forever on a page that won't be translated. A page that failed shows the original, as today.

## Goals

- A clear, playful sign on each untranslated page, in both reading modes (page by page and the scrolling column), on
  phones as well as desktops.
- The swap to the translated page looks smooth, not like a flash.

## Non-goals

- A progress figure or per-page percentage.
- Any server change, including pushing news of a finished page (the reader keeps checking every 5 s).
- The "glowing bubbles" idea, which needs bubble positions from the server.

## Anti-goals (a failure even if it works)

- The sweep or pill makes the original page hard to read.
- It runs on a page that's already translated, or on a page that will never be translated.
- It takes taps: the overlay must never block page turns, zoom or the reader's tap zones.

## Constraints

- Public repo: no private hosts or data; the mockup page is not linked here.
- Accessibility: `prefers-reduced-motion: reduce` stops both animations. The pill stays as a still sign, and the sweep
  isn't drawn. The pill carries a spoken label through the app's string table: `tr('Translating this page')`.
- Performance: CSS animations on `transform` and `opacity` only. A page outside the render window draws no overlay.
  Nothing new is fetched.

## Approaches considered

1. **One overlay per page, in the shared page component (chosen).** Each page decides from the chapter status it
   already has; it works in both reading modes and only on the pages that need it.
2. **One overlay for the whole screen.** Simpler, but in the scrolling column a finished page and an unfinished one are
   often on screen together, and it would sweep both.
3. **Server pushes a finished page at once.** A snappier swap, but a server change, and not what was asked.

## Decided

- A pure function in `web/lib/readerTranslate.ts` decides whether a page shows it, from the chapter status, the page
  number and whether translated pages are on. Tests cover each case under "When it shows".
- The overlay is one small component used by both renderers in `web/components/ReaderPage.tsx` (and the paged slide in
  `web/app/reader/page.tsx`). It's laid over the drawn page box with `pointer-events: none`.
- Cross-fade: when a page's address changes from the original to the translated one, the original stays until the new
  image's `load`. If the translated image fails, the original stays and the reader's usual image retry applies.

## Left to the builder

- The exact keyframes, gradient stops and pen path, matching the description above.
- How the overlay fits the reader's crop and wide-page split boxes: it covers the part of the page that's drawn.
- Whether the cross-fade lives in the page component or a small wrapper, as long as both reading modes get it.
