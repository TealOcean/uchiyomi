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
 */

interface Want { bookId: string; lang: string; pages: number[]; at: number }
const wants = new Map<string, Want>();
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
 * What each stored translation is keyed by: the model it was made with and the pipeline's version. With a chapter,
 * also whether its pages are read by the page-vision helper (configured, and the series in a language it reads): those
 * are kept apart under `-vision`, so turning the helper on translates pages afresh and turning it off serves the old ones.
 */
export async function engineKey(bookId?: string): Promise<string | null> {
  const size = await installedSize();
  if (size === undefined) return null;
  const key = `${size ?? 'ext'}-v${PIPELINE_VERSION}`;
  if (!bookId || !(await visionSettings())) return key;
  const b = await one<{ series_id: string }>('SELECT series_id FROM lib_books WHERE id = $1', [bookId]);
  return b && visionLang((await seriesLanguage(b.series_id)).lang) ? `${key}${VISION_SUFFIX}` : key;
}

export const queueProblem = () => problem;
/** The pages of a chapter still to come, the one being translated now included (the reader keeps asking until it is in). */
export const pagesWanted = (bookId: string, lang: string) =>
  (wants.get(`${bookId}:${lang}`)?.pages.length ?? 0) + (working === `${bookId}:${lang}` ? 1 : 0);

/** Asks for a chapter's pages (in the order given), ahead of anything asked before. */
export function requestPages(bookId: string, lang: string, pages: number[]): void {
  if (!pages.length) { wants.delete(`${bookId}:${lang}`); return; }
  wants.set(`${bookId}:${lang}`, { bookId, lang, pages: [...pages], at: ++seq });
  // A key the helper turned down stays the problem until its settings change (the loop checks them).
  if (!(problem === REJECTED_PROBLEM && visionRejectedKnown())) problem = null;
  // A wait for the helper is cut short: this chapter may not need it (the helper itself is not asked any sooner).
  wakeVisionWait();
  startLoop();
}

/**
 * Starts the worker again for the pages still waiting, if it stopped (a key the helper turned down stops it until the
 * settings change): the admin's save of new helper settings calls this, as does the admin GET once the helper takes\n * the same key again, so those pages go without the reader asking.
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

/** Tests: resolves once the worker has nothing left to do. */
export async function _queueSettled(): Promise<void> {
  while (loop) await loop;
}

/** Forgets every request (the switch was turned off, the engine removed). */
export function clearQueue(): void { wants.clear(); wakeVisionWait(); }

/** An error that no other page would avoid: stop here and say so, rather than failing every page in turn. */
const engineWide = (m: string) => /not installed|not enough free memory|stopped while loading|took too long to load|OCR worker/i.test(m);

/**
 * The newest ask whose pages can go now, with its engine key. Otherwise, when every ask waits for the helper: how long
 * until it may be tried again, or null when its key was turned down (nothing to do until the settings change).
 */
async function nextWant(): Promise<{ w: Want; key: string } | { wait: number | null } | null> {
  const asks = [...wants.values()].sort((a, b) => b.at - a.at);
  if (!asks.length) return null;
  let wait: number | null = null;
  const cfg = await visionSettings();
  for (const w of asks) {
    const key = await engineKey(w.bookId);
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
    const next = await nextWant();
    if (!next) break;
    if ('wait' in next) {
      if (next.wait === null) { problem = REJECTED_PROBLEM; break; }
      problem = DOWN_PROBLEM;
      await visionWait(next.wait);
      continue;
    }
    const { w, key } = next;
    const page = w.pages.shift();
    if (page == null) { wants.delete(`${w.bookId}:${w.lang}`); continue; }
    // Counted as waiting from the moment it leaves the list, the check below included: a reader asking in between was
    // told "nothing waits" and stopped asking with this page still to come.
    working = `${w.bookId}:${w.lang}`;
    try {
      const have = await one(`SELECT 1 FROM page_translations WHERE book_id = $1 AND page = $2 AND lang = $3 AND engine = $4 AND status = 'done'`,
        [w.bookId, page, w.lang, key]);
      if (have) continue;
      await translatePage(w.bookId, page, w.lang, key);
      if (key.endsWith(VISION_SUFFIX)) {
        noteVisionOk();
        // A key turned down at step 2 (pagesVision.ts) still lets the page be stored, and is the problem from here on.
        if (problem === DOWN_PROBLEM || problem === REJECTED_PROBLEM) problem = visionRejectedKnown() ? REJECTED_PROBLEM : null;
      }
    } catch (e) {
      const msg = (e as Error).message;
      // The helper down or the key turned down: the page goes back to the front of its chapter, never failed.
      if (e instanceof VisionDown || e instanceof VisionRejected) {
        if (wants.get(`${w.bookId}:${w.lang}`) === w) w.pages.unshift(page);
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
