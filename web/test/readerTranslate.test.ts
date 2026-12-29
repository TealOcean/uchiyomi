// Translated pages (v0.85.0, lib/readerTranslate.ts): a page the server has translated is asked for with `tl` and its
// stamp, every other page exactly as before; the reader asks for a chapter from the page it is on and keeps asking only
// while the server has pages of it to do; the switch is per title, and shows only where the server offers it.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'fs';
import { join } from 'path';
import {
  aheadProgress, askBackFrom, canClearTranslations, clearChapterTranslations, isTranslationSwap, nextUnread, pageTranslating, textMode, textQuery,
  translatedSrc, translating, type AheadStatus, type TranslateStatus,
} from '../lib/readerTranslate';

const read = (p: string) => readFileSync(join(__dirname, '..', p), 'utf8');
const st = (o: Partial<TranslateStatus> = {}): TranslateStatus => ({ available: true, problem: null, pages: {}, failed: [], pending: 0, ...o });

test('a translated page gets tl and its stamp; any other page keeps its address exactly', () => {
  assert.equal(translatedSrc('/img/books/b_1/page/3', 'pt-BR', '1760000000000'), '/img/books/b_1/page/3?tl=pt-BR&tv=1760000000000');
  assert.equal(translatedSrc('/img/books/b_1/page/3?fit=1080', 'en', '17'), '/img/books/b_1/page/3?fit=1080&tl=en&tv=17');
  // Reintroduce by adding tl whatever the stamp: every page not done yet is asked for at the translated address, and the
  // reader shows the original from an address that will never change to the translation.
  assert.equal(translatedSrc('/img/books/b_1/page/3', 'en', undefined), '/img/books/b_1/page/3');
});

test('"Translating… n/N" shows while the server still has pages of the chapter, and not after', () => {
  assert.deepEqual(translating(st({ pages: { 1: 'a', 2: 'b' }, pending: 3 }), 5), { done: 2, total: 5 });
  // Reintroduce by trusting `pending` alone: a chapter opened again says "Translating… 5/5" until the next answer.
  assert.equal(translating(st({ pages: { 1: 'a', 2: 'b', 3: 'c', 4: 'd', 5: 'e' }, pending: 1 }), 5), null, 'all there');
  assert.equal(translating(st({ pages: { 1: 'a' }, pending: 0 }), 5), null, 'finished, or stopped');
  assert.equal(translating(st({ available: false, pending: 2 }), 5), null, 'off');
  assert.equal(translating(undefined, 5), null, 'not asked');
});

test('the reader asks from the page it is on, polls only while pages wait, and shows a done page translated', () => {
  const page = read('app/reader/page.tsx');
  assert.match(page, /askTranslation\(activeChapter\.id, Math\.max\(1, pageInChapter\)\)/);
  // The next chapter once this one is done, from its first page.
  assert.match(page, /if \(!trOn \|\| !nextId \|\| !trHere \|\| trHere\.pending > 0\) return;\n\s+askTranslation\(nextId, 1\);/);
  // Reintroduce polling whatever the state: every open reader asks the server every 5 s for ever.
  assert.match(page, /const trPendingIds = trOn \? Object\.keys\(trStatus\)\.filter\(\(id\) => trStatus\[id\]\.pending > 0\)/);
  assert.match(page, /if \(document\.visibilityState !== 'visible'\) return;/);
  assert.match(page, /return translatedSrc\(src, trLang, trOn \? trStatus\[ch\.id\]\?\.pages\[flat\[i\]\.number\] : undefined, translateAll\);/);
  // The title's memory, like the spread shift.
  assert.match(page, /setTranslate\(memory\.translate === true\);/);
  assert.match(page, /saveSeriesPrefs\(seriesId0, \{ translate: v \}\)/);
  assert.match(page, /onTranslate=\{trOffer\?\.available \? applyTranslate : undefined\}/);
});

test('the switch shows only where the server offers it, and Admin → Settings offers the engine except on desktop', () => {
  assert.match(read('components/ReaderSettings.tsx'), /\{onTranslate && \(\n\s+<div className="py-3" data-reader-translate>/);
  assert.match(read('components/AdminSettings.tsx'), /\{!desktop && <TranslateRow \/>\}/);
  const row = read('components/TranslateSettings.tsx');
  // The admin sees what Download costs before pressing it, and the row is gone where the server cannot run it.
  assert.match(row, /if \(!st \|\| st\.state === 'unsupported'\) return null;/);
  assert.match(row, /\{ size: bytes\(st\.need\), memory: bytes\(st\.ram\) \}/);
});


// Clear translations (2026-12-09): an admin drops a chapter's stored translations from the reader; nothing is
// retranslated by the clear, only by reading on.
test('only an online admin with a chapter may clear', () => {
  assert.equal(canClearTranslations('admin', true, 'b1'), true);
  assert.equal(canClearTranslations('user', true, 'b1'), false);
  assert.equal(canClearTranslations(undefined, true, 'b1'), false);
  assert.equal(canClearTranslations('admin', false, 'b1'), false);
  assert.equal(canClearTranslations('admin', true, undefined), false);
});

test('a declined confirmation sends nothing', async () => {
  const calls: unknown[] = [];
  const out = await clearChapterTranslations(async (...a) => { calls.push(a); return { cleared: 1 }; }, 'b1', () => false);
  assert.equal(out, null);
  assert.deepEqual(calls, []);
});

test('a confirmed clear posts once to the chapter route', async () => {
  const calls: unknown[] = [];
  const out = await clearChapterTranslations(async (...a) => { calls.push(a); return { cleared: 7 }; }, 'b/1', () => true);
  assert.equal(out, 7);
  assert.deepEqual(calls, [['/api/admin/books/b%2F1/translations/clear', { confirm: true }]]);
});

test('the reader offers the clear to admins and re-asks only while translating', () => {
  const page = read('app/reader/page.tsx');
  assert.match(page, /onClearTranslations=\{canClearTranslations\(user\?\.role, serverOnline, activeChapter\?\.id\) \? clearTranslations : undefined\}/);
  // After a clear the chapter's status is forgotten; a new translation is asked for only when the switch is on.
  assert.match(page, /trAsked\.current\.delete\(id\);\n\s+setTrStatus\(\(cur\) => \{ const next = \{ \.\.\.cur \}; delete next\[id\]; return next; \}\);\n\s+if \(trOn\) askTranslation\(id, Math\.max\(1, pageInChapter\)\);/);
  assert.match(read('components/ReaderSettings.tsx'), /\{onClearTranslations && \(/);
});

test('a status answer sent before a clear never puts the cleared stamps back', () => {
  // Review (2026-12-09): a poll or ask in flight when the clear lands answered with the old stamps and, when it also
  // said nothing was pending, kept the old translated page on screen until a reload.
  const page = read('app/reader/page.tsx');
  assert.match(page, /const trGen = useRef<Record<string, number>>\(\{\}\);/);
  assert.match(page, /trGen\.current\[id\] = \(trGen\.current\[id\] \?\? 0\) \+ 1;/);
  // Every status answer is kept only if no clear happened since its request went out.
  // The third is the ask after going back (2026-12-12), whose guard returns early; its own test pins that shape.
  assert.equal((page.match(/const gen = trGen\.current\[id\];/g) ?? []).length, 3);
  assert.equal((page.match(/if \(trGen\.current\[id\] !== gen\) return;/g) ?? []).length, 1);
  assert.equal((page.match(/if \(trGen\.current\[id\] === gen\) setTrStatus\(\(cur\) => \(\{ \.\.\.cur, \[id\]: st \}\)\);/g) ?? []).length, 2);
});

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

test('every page the reader draws can carry the translating sign, and a downloaded chapter never does', () => {
  const page = read('app/reader/page.tsx');
  assert.match(page, /pageTranslating\(trStatus\[[^\]]+\], [^,]+, trOn && !\w+\.offline[,)]/);
  const row = read('components/ReaderPage.tsx');
  for (const name of ['ReaderPageRow', 'SlideRegion', 'SlidePending', 'SlideTurned', 'SlideTurnedPair']) {
    const body = row.slice(row.indexOf(`function ${name}`));
    assert.match(body.slice(0, 4000), /translating/, `${name} takes the prop`);
  }
  assert.equal((row.match(/<TranslatingOverlay /g) ?? []).length >= 5, true, 'drawn in each');
  // The ordinary paged page (the bare ReaderImg) gets the overlay too.
  assert.match(page, /<TranslatingOverlay /);
});

test('the translating sign on an ordinary paged page covers the drawn image, not the slide, and the image keeps its size', () => {
  const page = read('app/reader/page.tsx');
  // The page row is the size container the image's caps are measured against: 100cqh is the max-h-full it had as a bare
  // flex item, 50cqw / 100cqw its max-w-[50%] / max-w-full. Fit width grows the row with its page, so it is no container.
  assert.match(page, /\$\{widthOnly \? 'min-h-full items-start' : 'h-full items-center \[container-type:size\]'\}/);
  const img = /className=\{`block max-h-\[100cqh\] object-contain \$\{idxs\.length === 2 \? 'max-w-\[50cqw\]' : 'max-w-\[100cqw\]'\}`\}/;
  // The ordinary page: a box that shrinks to the image (no h-full, which made it as tall as the slide), the sign in it.
  // Reintroduce the missing page's `h-full` box and the sweep and pill land in the bars above and below a page.
  assert.match(page, new RegExp(String.raw`<div key=\{p\.key\} className="relative"\s+style=\{\{ transform: pageZoom !== 1 \? \`scale\(\$\{pageZoom\}\)\` : undefined \}\}>\s*<ReaderImg [^>]*` + img.source + String.raw`[^>]*\/>\s*<TranslatingOverlay `));
  // A page still waiting for its margins: the same box and image outside Fit width.
  assert.match(page, /boxClassName=\{widthOnly \? `relative shrink-0 \$\{idxs\.length === 2 \? 'w-1\/2' : 'w-full'\}` : 'relative'\}\s*className=\{widthOnly \? 'block h-auto w-full' : `block max-h-\[100cqh\] object-contain \$\{idxs\.length === 2 \? 'max-w-\[50cqw\]' : 'max-w-\[100cqw\]'\}`\}/);
});

test('only the swap to a translated page waits for the new image; any other change of address is at once', () => {
  assert.equal(isTranslationSwap('/img/books/b_1/page/3', '/img/books/b_1/page/3?tl=en&tv=17'), true);
  assert.equal(isTranslationSwap('/img/books/b_1/page/3?fit=1080', '/img/books/b_1/page/3?fit=1080&tl=en&tv=17'), true);
  // Reintroduce by not knowing `tx=all` (#519): with text outside bubbles on, the page flashes empty at every swap.
  assert.equal(isTranslationSwap('/img/books/b_1/page/3?fit=1080', '/img/books/b_1/page/3?fit=1080&tl=en&tx=all&tv=17'), true);
  assert.equal(isTranslationSwap('/img/books/b_1/page/3?fit=1080', '/img/books/b_1/page/3?fit=1440'), false, 'fit width');
  assert.equal(isTranslationSwap('/img/books/b_1/page/3', '/img/books/b_1/page/4?tl=en&tv=17'), false, 'another page');
  const img = read('components/ReaderPage.tsx');
  const body = img.slice(img.indexOf('export function ReaderImg'));
  assert.match(body, /isTranslationSwap\(/);
  // A translated image that fails to preload falls through to the new address, so the <img> loads it itself and the
  // usual retry applies; the original is not kept for good.
  assert.match(body, /\}\s*\},\s*\(\) => \{\s*if \(live\) setHeld\(src\)/);
});

test('I3: a page before the one the chapter was asked from shows no sign, since the server never queued it', () => {
  const waiting = st({ pages: { 5: 'a' }, pending: 4 });
  assert.equal(pageTranslating(waiting, 3, true, 4), false, 'below from: not queued');
  assert.equal(pageTranslating(waiting, 4, true, 4), true, 'from itself');
  assert.equal(pageTranslating(waiting, 6, true, 4), true, 'after from');
  assert.equal(pageTranslating(waiting, 5, true, 4), false, 'after from, done');
  assert.equal(pageTranslating(waiting, 1, true), true, 'from unknown: as before');
  const page = read('app/reader/page.tsx');
  // Remembered per chapter where the ask goes out, forgotten where trAsked is, and handed to pageTranslating.
  assert.match(page, /const trFrom = useRef<Record<string, number>>\(\{\}\);/);
  assert.match(page, /trAsked\.current\.add\(id\);\s*trFrom\.current\[id\] = from;/);
  assert.match(page, /delete trFrom\.current\[id\];\s*delete trSent\.current\[id\];\s*trAsked\.current\.delete\(id\);/);
  assert.match(page, /pageTranslating\(trStatus\[ch\.id\], n, trOn && !ch\.offline, trFrom\.current\[ch\.id\]\)/);
});

test('a chapter opened part-way is asked for from the page it opens on, not from the page the reader held before it moved there', () => {
  // The chapter is in hand several renders before the reader moves to its opening page; until then `current` is page 1, or
  // wherever the last chapter was left. The effect itself is run over those renders, its dependencies compared as React does.
  const page = read('app/reader/page.tsx');
  const effect = page.match(/useEffect\(\(\) => \{\n((?:(?!useEffect\()[\s\S])*?askTranslation\(activeChapter\.id, Math\.max\(1, pageInChapter\)\);[\s\S]*?)\n  \}, \[([^\]]*)\]\);/);
  assert.ok(effect, 'the effect that first asks for the chapter on screen');
  type Render = { id: string; pageInChapter: number; placed: boolean };
  const asksOver = (renders: Render[]) => {
    const asks: [string, number][] = [];
    let last: unknown[] | undefined;
    for (const { id, pageInChapter, placed } of renders) {
      const scope = {
        trOn: true, trEpoch: 0, translateAll: false, activeChapter: { id, offline: false }, pageInChapter, placed,
        // As the reader's own: a chapter already asked for is not asked for again.
        askTranslation: (book: string, from: number) => { if (!asks.some(([b]) => b === book)) asks.push([book, from]); },
      };
      const run = (body: string) => new Function(...Object.keys(scope), body)(...Object.values(scope));
      const deps: unknown[] = run(`return [${effect[2]}]`);
      if (!last || deps.some((d, i) => !Object.is(d, last![i]))) run(effect[1]);
      last = deps;
    }
    return asks;
  };
  // Reintroduce by dropping `placed` from the effect: page 1 is asked for, and pages 1-4 are translated before page 5.
  assert.deepEqual(asksOver([{ id: 'a', pageInChapter: 1, placed: false }, { id: 'a', pageInChapter: 5, placed: true }]), [['a', 5]]);
  // Jumping on from page 20 of one chapter to the start of the next: pages 1-19 of the new one must not be left out.
  assert.deepEqual(asksOver([
    { id: 'a', pageInChapter: 20, placed: true }, { id: 'a', pageInChapter: 20, placed: false },
    { id: 'b', pageInChapter: 20, placed: false }, { id: 'b', pageInChapter: 1, placed: true },
  ]), [['a', 20], ['b', 1]]);
  // Opening on page 1 moves nowhere, and still asks.
  assert.deepEqual(asksOver([{ id: 'a', pageInChapter: 1, placed: false }, { id: 'a', pageInChapter: 1, placed: true }]), [['a', 1]]);
  // `placed` goes with the page: set in the commit that sets it, cleared when another chapter starts to load.
  assert.match(page, /setCurrent\(idx\);\n\s+setPlaced\(true\);/);
  assert.match(page, /setReady\(false\);\n\s+setPlaced\(false\);/);
  // The ask for earlier pages waits too: a chapter opened a second time is not "gone back" in while it loads.
  assert.match(page, /if \(!trOn \|\| !placed \|\| !activeChapter \|\| activeChapter\.offline\) return;\n\s+const id = activeChapter\.id;/);
});

test('going back before the page a chapter was asked from asks again from there, so those pages are translated too', () => {
  // Owner, 2026-12-11: opened at page 25, went back to 17, which got no sign; the server had never queued it.
  assert.equal(askBackFrom(25, 17), 17, 'before from: ask from here');
  assert.equal(askBackFrom(25, 25), null, 'at from: already queued');
  assert.equal(askBackFrom(25, 93), null, 'after from: already queued');
  assert.equal(askBackFrom(undefined, 17), null, 'not asked yet: the first ask covers it');
  assert.equal(askBackFrom(25, 0), null, 'no page yet');
  const page = read('app/reader/page.tsx');
  // Review (2026-12-11): the server keeps only a chapter's latest ask, so back at 17 then forward to 20 sent 17 then 20,
  // and 17-19 were dropped again. Asks go out one at a time in the order made, and only ever lower than the lowest sent.
  assert.match(page, /const ask = \(trChain\.current\[id\] \?\? Promise\.resolve\(\)\)\.catch\(\(\) => \{\}\)\.then\(\(\) =>\s*api<TranslateStatus>\(`\/api\/books\/\$\{encodeURIComponent\(id\)\}\/translations`, \{ method: 'POST', json: \{ lang: trLang, from, \.\.\.textMode\(translateAll\) \}, signal: AbortSignal\.timeout\(20_000\) \}\)\);\s*trChain\.current\[id\] = ask;/);
  assert.match(page, /trFrom\.current\[id\] = from;\s*trSent\.current\[id\] = from;/);
  assert.match(page, /sendAsk\(id, from\)\n/);
  // No other path posts a translation ask.
  assert.equal((page.match(/translations`, \{ method: 'POST'/g) ?? []).length, 1);
  const body = page.slice(page.indexOf('const t = setTimeout(() => {\n      const back = askBackFrom('));
  // Worked out when the page has settled, against the lowest page sent; `from` (the sign) moves down only once taken.
  assert.match(body, /^const t = setTimeout\(\(\) => \{\s*const back = askBackFrom\(trSent\.current\[id\], pageInChapter\);\s*if \(back === null\) return;\s*trSent\.current\[id\] = back;/);
  assert.match(body, /sendAsk\(id, back\)\s*\.then\(\(st\) => \{\s*if \(trGen\.current\[id\] !== gen\) return;\s*trFrom\.current\[id\] = Math\.min\(trFrom\.current\[id\] \?\? back, back\);/);
  assert.match(body, /\.catch\(\(\) => \{ if \(trSent\.current\[id\] === back\) trSent\.current\[id\] = trFrom\.current\[id\]; \}\);\s*\}, 600\);\s*return \(\) => clearTimeout\(t\);/);
  assert.match(page, /\}, \[trOn, placed, activeChapter\?\.id, pageInChapter, trLang, translateAll\]\);/);
});

test('refreshing edited pages forgets what was asked, so the chapter on screen is asked again', () => {
  // Review (2026-12-11): the refresh dropped every status but kept trAsked, so askTranslation returned early, no status
  // came back, nothing polled, and the chapter's translation stopped showing until it was reopened.
  const page = read('app/reader/page.tsx');
  const refresh = page.slice(page.indexOf('const refreshEditedPages = useCallback('), page.indexOf('useLayoutEffect(() => {\n    const anchor = cleanupAnchor.current;'));
  assert.match(refresh, /forgetAsks\(\);/);
  assert.doesNotMatch(refresh, /setTrStatus\(\{\}\)/);
  // Every chapter asked is forgotten: answers already on their way are dropped, and the ask effect runs again.
  const forget = page.slice(page.indexOf('const forgetAsks = useCallback('));
  assert.match(forget, /^const forgetAsks = useCallback\(\(\) => \{\s*for \(const id of new Set\(\[\.\.\.trAsked\.current, \.\.\.Object\.keys\(trSent\.current\)\]\)\) trGen\.current\[id\] = \(trGen\.current\[id\] \?\? 0\) \+ 1;\s*trAsked\.current\.clear\(\);\s*trFrom\.current = \{\};\s*trSent\.current = \{\};\s*setTrStatus\(\{\}\);\s*\}, \[\]\);/);
  // Review (2026-12-11): asked again only once the reader is back on its page. The refresh renders the new page list with
  // the old index first, so an ask from that render could start from the wrong page, or the wrong chapter.
  assert.match(page, /cleanupAnchor\.current = null;\s*jumpTo\(startIndex\(flat, ci, anchor\.page\)\);\s*setTrEpoch\(\(e\) => e \+ 1\);/);
  assert.match(refresh, /cleanupAnchor\.current = anchor;\s*forgetAsks\(\);\s*if \(!anchor\) setTrEpoch\(\(e\) => e \+ 1\);/);
  // An ask that fails after a forget or a clear no longer forgets the newer ask made since.
  assert.match(page, /\.catch\(\(\) => \{ if \(trGen\.current\[id\] === gen\) trAsked\.current\.delete\(id\); \}\);/);
  assert.match(page, /askTranslation\(activeChapter\.id, Math\.max\(1, pageInChapter\)\);\s*\/\/ eslint-disable-next-line react-hooks\/exhaustive-deps\s*\}, \[trOn, placed, activeChapter\?\.id, trEpoch, translateAll\]\);/);
});

// ---- #519 ----

test('#519: "Also translate text outside speech bubbles" asks for and shows its own translations; off, every address is as before', () => {
  // Reintroduce by dropping `tx=all`: the opt-in reader is shown the default mode's picture (or none at all).
  assert.equal(translatedSrc('/img/books/b_1/page/3', 'en', '17', true), '/img/books/b_1/page/3?tl=en&tx=all&tv=17');
  assert.equal(translatedSrc('/img/books/b_1/page/3', 'en', '17', false), '/img/books/b_1/page/3?tl=en&tv=17');
  assert.equal(translatedSrc('/img/books/b_1/page/3', 'en', undefined, true), '/img/books/b_1/page/3');
  // Reintroduce by always sending `text`: the default reader's requests change shape.
  assert.deepEqual([textMode(false), textQuery(false)], [{}, '']);
  assert.deepEqual([textMode(true), textQuery(true)], [{ text: 'all' }, '&text=all']);
  const page = read('app/reader/page.tsx');
  assert.match(page, /setTranslateAll\(memory\.translateAll === true\);/);
  assert.match(page, /json: \{ lang: trLang, from, \.\.\.textMode\(translateAll\) \}/);
  // A switch under Translate pages, and only while that is on.
  // Reintroduce by showing it always: a reader with translation off sees a switch that does nothing.
  assert.match(read('components/ReaderSettings.tsx'), /\{translate && onTranslateAll && \(/);
});

test('#519: the next unread chapters to translate ahead are the unread ones after the last read, in reading order', () => {
  const b = (number: number, completed = false, pruned = false) => ({ id: `b${number}`, number, pruned, readProgress: completed ? { completed } : null });
  // Chapter 2 was skipped long ago; reading is at 4. Reintroduce by taking every unread: chapter 2 comes first.
  assert.deepEqual(nextUnread([b(5), b(1, true), b(2), b(3, true), b(4, true), b(6), b(7)], 2).map((x) => x.number), [5, 6]);
  // A chapter whose file is gone has no pages to translate.
  assert.deepEqual(nextUnread([b(1, true), b(2, false, true), b(3)], 5).map((x) => x.number), [3]);
  // All read after the last: from the start of what is unread; nothing read yet: from chapter 1.
  assert.deepEqual(nextUnread([b(1), b(2, true)], 3).map((x) => x.number), [1]);
  assert.deepEqual(nextUnread([b(2), b(1)], 1).map((x) => x.number), [1]);
});

test('#519: the band counts the chapters still waiting and their pages, and offers Cancel only for ones the viewer may stop', () => {
  const s = (chapters: AheadStatus['chapters']): AheadStatus => ({ available: true, problem: null, chapters });
  assert.equal(aheadProgress(s([])), null, 'nothing waits: no band');
  assert.equal(aheadProgress({ ...s([{ id: 'a', number: 1, pages: 10, done: 2, waiting: 8, mine: true }]), available: false }), null);
  // Reintroduce by summing `waiting` instead of `done`: the ring runs backwards.
  assert.deepEqual(aheadProgress(s([
    { id: 'a', number: 1, pages: 10, done: 4, waiting: 6, mine: false },
    { id: 'b', number: 2, pages: 20, done: 0, waiting: 20, mine: true },
  ])), { chapters: 2, done: 4, total: 30, mine: true });
  assert.equal(aheadProgress(s([{ id: 'a', number: 1, pages: 10, done: 0, waiting: 10, mine: false }]))?.mine, false);
  // The series page: a chapter's menu, the select bar and More, each only while the server offers it.
  const series = read('app/series/page.tsx');
  assert.match(series, /onTranslate=\{ahead\.available && !b\.pruned && authStatus !== 'offline' \?/);
  assert.match(series, /\{ahead\.available && <button disabled=\{acting \|\| !translatable\.length\} onClick=\{bulkTranslate\}/);
  assert.match(series, /mayTranslate: ahead\.available && aheadUnread\.length > 0,/);
  // Reintroduce by not turning Translate pages on: a chapter translated ahead opens with its original pages.
  assert.match(read('components/TranslateAhead.tsx'), /saveSeriesPrefs\(seriesId, \{ translate: true \}\);/);
});

test('#519: switching the mode forgets what was asked, so an answer on its way for the other mode is dropped', () => {
  // Reintroduce by clearing trAsked and the status alone: a late answer puts the other mode's stamps back, and the asks
  // from an earlier page (trSent) are taken for this mode's.
  const page = read('app/reader/page.tsx');
  assert.match(page, /const applyTranslateAll = \(v: boolean\) => \{[^}]*forgetAsks\(\);\s*setTranslateAll\(v\);/);
  // Every poll asks about the mode shown.
  assert.match(page, /translations\?lang=\$\{encodeURIComponent\(trLang\)\}\$\{textQuery\(translateAll\)\}`/);
});
