import { one } from '../db';
import { seriesLanguage } from '../seriesLang';
import { installedSize, stopEngine } from './engine';
import { PIPELINE_VERSION, recordFailure, translatePage } from './pages';
import { VisionDown, VisionRejected, visionLang } from './vision';
import {
  DOWN_PROBLEM, REJECTED_PROBLEM, noteVisionDown, noteVisionOk, noteVisionRejected, visionBlocked, visionRejectedKnown,
  visionWait, wakeVisionWait,
} from './visionRetry';
import { VISION_SUFFIX, visionSettings } from './visionSettings';

/**
 * The pages waiting to be translated, one at a time: a page is a CPU's worth of work for several seconds, and two at
 * once would only make both slower. The reader asks for a chapter from the page it is on (POST
 * /api/books/:id/translations); the newest ask goes first, so whatever is open now is what gets done.
 *
 * #519: a chapter can also be translated ahead of time, from the series page (POST /api/series/:id/translations). Those
 * asks wait BEHIND every reader's, oldest first (the chapters in the order they were asked for), through the same one
 * page at a time and the same stored translations, so a chapter opened later shows its pages translated at once. They
 * can be cancelled; a reader's ask for the same chapter takes it over.
 *
 * `all` (#519, opt-in): "Also translate text outside speech bubbles". Its translations are stored under their own
 * engine key (`<key>-all`), never mixed with the default ones: the same page reads differently in the two modes.
 */

/** A translate-ahead ask: who asked (the one who may cancel it, with an admin), for which series, and its page count. */
export interface Ahead { by: string; seriesId: string; total: number }
interface Want { bookId: string; lang: string; all: boolean; pages: number[]; at: number; ahead?: Ahead }
const wants = new Map<string, Want>();
/** At most this many chapters wait to be translated ahead, server-wide: a household's asks, not a whole library's. */
export const AHEAD_MAX = 60;
const wantKey = (bookId: string, lang: string, all = false) => `${bookId}:${lang}${all ? ':all' : ''}`;
/** The worker, while it runs: one at a time. */
let loop: Promise<void> | null = null;
/** Asks in order: the newest goes first. */
let seq = 0;
/** The chapter (book:lang) whose page is being translated right now. */
let working: string | null = null;
/** Why the queue stopped short of its pages (no free memory, engine missing): shown in the reader and in Settings. */
let problem: string | null = null;

export async function translateOn(): Promise<boolean> {
  const r = await one<{ on: boolean }>('SELECT translate_pages AS "on" FROM server_settings WHERE id = 1').catch(() => null);
  return !!r?.on;
}

/**
 * What each stored translation is keyed by: the model it was made with and the pipeline's version, then `-all` for "Also
 * translate text outside speech bubbles" (#519). With a chapter, also whether its pages are read by the page-vision
 * helper (configured, and the series in a language it reads): those are kept apart under `-vision`, always last, so
 * turning the helper on translates pages afresh and turning it off serves the old ones.
 */
export async function engineKey(bookId?: string, all = false): Promise<string | null> {
  const size = await installedSize();
  if (size === undefined) return null;
  const key = `${size ?? 'ext'}-v${PIPELINE_VERSION}${all ? '-all' : ''}`;
  if (!bookId || !(await visionSettings())) return key;
  const b = await one<{ series_id: string }>('SELECT series_id FROM lib_books WHERE id = $1', [bookId]);
  return b && visionLang((await seriesLanguage(b.series_id)).lang) ? `${key}${VISION_SUFFIX}` : key;
}

export const queueProblem = () => problem;
/** The pages of a chapter still to come, the one being translated now included (the reader keeps asking until it is in). */
export const pagesWanted = (bookId: string, lang: string, all = false) =>
  (wants.get(wantKey(bookId, lang, all))?.pages.length ?? 0) + (working === wantKey(bookId, lang, all) ? 1 : 0);

/** Starts the worker for pages just asked for. */
function kick(): void {
  // A key the helper turned down stays the problem until its settings change (the loop checks them).
  if (!(problem === REJECTED_PROBLEM && visionRejectedKnown())) problem = null;
  // A wait for the helper is cut short: this chapter may not need it (the helper itself is not asked any sooner).
  wakeVisionWait();
  startLoop();
}

/**
 * Starts the worker again for the pages still waiting, if it stopped (a key the helper turned down stops it until the
 * settings change): the admin's save of new helper settings calls this, as does the admin GET once the helper takes
 * the same key again, so those pages go without the reader asking.
 */
export function resumeQueue(): void {
  // A turned-down key that is no longer known (its rejection cleared) is no longer the problem.
  if (problem === REJECTED_PROBLEM && !visionRejectedKnown()) problem = null;
  if (wants.size) startLoop();
}

function startLoop(): void {
  // Never an unhandled rejection (the process would exit): a failure the loop did not expect (the database gone, say)
  // stops it, and says so where an admin looks.
  loop ??= run().catch((e: unknown) => { problem = (e as Error).message; wants.clear(); }).finally(() => { loop = null; });
}

/** Asks for a chapter's pages (in the order given), ahead of anything asked before. A reader's ask: it goes first. */
export function requestPages(bookId: string, lang: string, pages: number[], all = false): void {
  const k = wantKey(bookId, lang, all);
  const cur = wants.get(k);
  // A chapter waiting to be translated ahead (#519) that its reader opens now: the reader's pages first, and the
  // earlier pages the ahead ask still had after them, so opening it in the middle loses none of them.
  const rest = cur?.ahead ? cur.pages.filter((p) => !pages.includes(p)) : [];
  if (!pages.length && !rest.length) { wants.delete(k); return; }
  wants.set(k, { bookId, lang, all, pages: [...pages, ...rest], at: ++seq });
  kick();
}

/**
 * Translate ahead (#519): chapters queued behind every reader's ask, in the order given. A chapter a reader is already
 * translating is left to the reader's ask; one already waiting ahead keeps its place. Answers how many were queued and
 * how many did not fit under AHEAD_MAX.
 */
export function queueAhead(items: { bookId: string; pages: number[] }[], lang: string, all: boolean, ahead: Omit<Ahead, 'total'>):
  { queued: number; full: number } {
  let queued = 0, full = 0;
  let waiting = [...wants.values()].filter((w) => w.ahead).length;
  for (const it of items) {
    if (!it.pages.length) continue;
    const k = wantKey(it.bookId, lang, all);
    const cur = wants.get(k);
    if (cur) { queued++; continue; }
    if (waiting >= AHEAD_MAX) { full++; continue; }
    wants.set(k, { bookId: it.bookId, lang, all, pages: [...it.pages], at: ++seq, ahead: { ...ahead, total: it.pages.length } });
    waiting++; queued++;
  }
  if (queued) kick();
  return { queued, full };
}

/** The translate-ahead asks of a series in `lang` (and mode), each with the pages still to come (the one in work counted). */
export function aheadOf(seriesId: string, lang: string, all: boolean): { bookId: string; by: string; total: number; waiting: number }[] {
  const out: { bookId: string; by: string; total: number; waiting: number }[] = [];
  for (const [k, w] of wants) {
    if (!w.ahead || w.ahead.seriesId !== seriesId || w.lang !== lang || w.all !== all) continue;
    out.push({ bookId: w.bookId, by: w.ahead.by, total: w.ahead.total, waiting: w.pages.length + (working === k ? 1 : 0) });
  }
  return out;
}

/**
 * Cancels a series' translate-ahead asks in `lang` (and mode): `by`'s own, or everyone's for null (an admin). The page
 * being translated right now is finished and kept; nothing after it starts. Answers how many chapters were cancelled.
 */
export function cancelAhead(seriesId: string, lang: string, all: boolean, by: string | null): number {
  let n = 0;
  for (const [k, w] of wants) {
    if (!w.ahead || w.ahead.seriesId !== seriesId || w.lang !== lang || w.all !== all) continue;
    if (by !== null && w.ahead.by !== by) continue;
    wants.delete(k); n++;
  }
  // Nothing is left to wait for the helper: end the wait, and stop saying so.
  if (n && !wants.size) { if (problem === DOWN_PROBLEM) problem = null; wakeVisionWait(); }
  return n;
}

/**
 * The order asks are worked in: a reader's first, the newest of them (whatever is open now); then the translate-ahead
 * ones, oldest first, so a series' chapters come in the order they were queued.
 */
const byTurn = (a: Want, b: Want): number => {
  if (!a.ahead !== !b.ahead) return a.ahead ? 1 : -1;
  return a.ahead ? a.at - b.at : b.at - a.at;
};

/** Tests: resolves once the worker has nothing left to do. */
export async function _queueSettled(): Promise<void> {
  while (loop) await loop;
}

/** Forgets every request (the switch was turned off, the engine removed). */
export function clearQueue(): void { wants.clear(); wakeVisionWait(); }

/** An error that no other page would avoid: stop here and say so, rather than failing every page in turn. */
const engineWide = (m: string) => /not installed|not enough free memory|stopped while loading|took too long to load|OCR worker/i.test(m);

/**
 * The first ask in turn (byTurn) whose pages can go now, with its engine key. Otherwise, when every ask waits for the helper: how long
 * until it may be tried again, or null when its key was turned down (nothing to do until the settings change).
 */
async function nextWant(): Promise<{ w: Want; key: string } | { wait: number | null } | null> {
  const asks = [...wants.values()].sort(byTurn);
  if (!asks.length) return null;
  let wait: number | null = null;
  const cfg = await visionSettings();
  for (const w of asks) {
    const key = await engineKey(w.bookId, w.all);
    if (!key) return null;
    const blocked = cfg && key.endsWith(VISION_SUFFIX) ? visionBlocked(cfg) : null;
    if (!blocked) return { w, key };
    if (blocked.why === 'down') wait = Math.min(wait ?? Infinity, blocked.ms);
  }
  return { wait };
}

async function run(): Promise<void> {
  for (;;) {
    if (!(await translateOn())) { wants.clear(); stopEngine(); break; }
    if (!(await engineKey())) { wants.clear(); break; }
    const asked = seq;
    const next = await nextWant();
    // Nothing left: a wait for the helper is over with it (every ask was cancelled, say).
    if (!next) { if (problem === DOWN_PROBLEM) problem = null; break; }
    if ('wait' in next) {
      // An ask made or cancelled while that was worked out woke nobody, since nothing waited yet: look again instead.
      if (seq !== asked || !wants.size) continue;
      if (next.wait === null) { problem = REJECTED_PROBLEM; break; }
      problem = DOWN_PROBLEM;
      await visionWait(next.wait);
      continue;
    }
    const { w, key } = next;
    const k = wantKey(w.bookId, w.lang, w.all);
    // ⚠️ The ask can have been replaced (a reader took a translate-ahead chapter over) or cancelled while the key was
    // read: work on what the map holds now, never on a stale copy.
    if (wants.get(k) !== w) continue;
    const page = w.pages.shift();
    if (page == null) { wants.delete(k); continue; }
    // Counted as waiting from the moment it leaves the list, the check below included: a reader asking in between was
    // told "nothing waits" and stopped asking with this page still to come.
    working = k;
    try {
      const have = await one(`SELECT 1 FROM page_translations WHERE book_id = $1 AND page = $2 AND lang = $3 AND engine = $4 AND status = 'done'`,
        [w.bookId, page, w.lang, key]);
      if (have) continue;
      await translatePage(w.bookId, page, w.lang, key, w.all);
      if (key.endsWith(VISION_SUFFIX)) {
        noteVisionOk();
        // A key turned down at step 2 (pagesVision.ts) still lets the page be stored, and is the problem from here on.
        if (problem === DOWN_PROBLEM || problem === REJECTED_PROBLEM) problem = visionRejectedKnown() ? REJECTED_PROBLEM : null;
      }
    } catch (e) {
      const msg = (e as Error).message;
      // The helper down or the key turned down: the page goes back to the front of its chapter, never failed.
      if (e instanceof VisionDown || e instanceof VisionRejected) {
        const cur = wants.get(k);
        if (cur === w) w.pages.unshift(page);
        // A reader took this translate-ahead chapter over meanwhile: the page is still owed, after the reader's own.
        else if (cur && w.ahead && !cur.pages.includes(page)) cur.pages.push(page);
        const cfg = await visionSettings();
        if (cfg && e instanceof VisionRejected) { noteVisionRejected(cfg); problem = REJECTED_PROBLEM; }
        else if (cfg) { noteVisionDown(cfg); problem = DOWN_PROBLEM; }
        continue;
      }
      if (engineWide(msg)) { problem = msg; wants.clear(); stopEngine(); break; }
      await recordFailure(w.bookId, page, w.lang, key, msg).catch(() => {});
    } finally {
      working = null;
    }
  }
}
