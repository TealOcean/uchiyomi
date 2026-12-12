/**
 * Translated pages (v0.85.0): what the reader needs from the server's translations, kept pure for the tests.
 *
 * The server translates a chapter one page at a time once the reader asks (POST /api/books/:id/translations) and keeps
 * each page's translation; the reader asks which pages are done (their stamps) and shows a done page by adding `tl` and
 * `tv` to its address. A page not done yet is the original, so nothing waits for the engine.
 */

/** A chapter's translations into the reader's language, as GET /api/books/:id/translations answers. */
export interface TranslateStatus {
  available: boolean;
  /** Why the server stopped translating (not enough free memory, say), or null. */
  problem: string | null;
  /** Each translated page (1-based) and its stamp. */
  pages: Record<string, string>;
  failed: number[];
  /** Pages of this chapter the server still has to do. */
  pending: number;
}

/** The page's address with its translation, when the server has one; the address as it was otherwise. */
export function translatedSrc(src: string, lang: string, stamp: string | undefined): string {
  if (!stamp) return src;
  return `${src}${src.includes('?') ? '&' : '?'}tl=${encodeURIComponent(lang)}&tv=${encodeURIComponent(stamp)}`;
}

/** Whether `next` is `prev` with a translation's `tl` and `tv` added and nothing else changed: the one change of
 *  address the reader waits on (the new image loads first). Any other change, such as another page or fit width, is false. */
export function isTranslationSwap(prev: string, next: string): boolean {
  const sep = prev.includes('?') ? '&' : '?';
  return next.startsWith(`${prev}${sep}tl=`) && /^tl=[^&]+&tv=[^&]+$/.test(next.slice(prev.length + 1));
}

/** How many of a chapter's pages are translated, while the server is still at it; null once it has finished or stopped. */
export function translating(s: TranslateStatus | undefined, total: number): { done: number; total: number } | null {
  if (!s?.available || s.pending <= 0 || total <= 0) return null;
  const done = Object.keys(s.pages).length;
  return done >= total ? null : { done, total };
}

/**
 * Whether a page shows the "translating" sign over its original (translating-page animation, 2026-12-11): the reader
 * has the setting on, the server offers translations and has not stopped, it still has pages of the chapter to do, and
 * this page is neither translated nor failed. `from` is the page the chapter was asked from (the server queues only `from`
 * to the end), so a page before it gets no sign; left out, every page counts.
 */
export function pageTranslating(s: TranslateStatus | undefined, page: number, on: boolean, from?: number): boolean {
  if (!on || !s?.available || s.problem !== null || s.pending <= 0) return false;
  if (from !== undefined && page < from) return false;
  return !s.pages[page] && !s.failed.includes(page);
}

/**
 * The page to ask a chapter again from when the reader goes back before the page it was asked from (2026-12-12): the
 * server queues only `from` to the end, so without a new ask those earlier pages are never translated. Null when no ask
 * is needed: not asked yet (the first ask covers the page), or the page is already queued.
 */
export function askBackFrom(from: number | undefined, page: number): number | null {
  return from !== undefined && page >= 1 && page < from ? page : null;
}

/** The reader's "Clear translations" (2026-12-09): admins only, online, with a chapter open. */
export function canClearTranslations(role: string | undefined, online: boolean, chapterId: string | undefined): boolean {
  return role === 'admin' && online && !!chapterId;
}

/**
 * Drops every stored translation of a chapter once the admin confirms; nothing is sent otherwise. The number cleared,
 * or null when the confirmation was declined.
 */
export async function clearChapterTranslations(
  post: (url: string, body: { confirm: true }) => Promise<{ cleared: number }>, bookId: string, confirm: () => boolean,
): Promise<number | null> {
  if (!confirm()) return null;
  return (await post(`/api/admin/books/${encodeURIComponent(bookId)}/translations/clear`, { confirm: true })).cleared;
}
