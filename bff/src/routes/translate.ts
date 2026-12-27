import type { FastifyInstance, FastifyRequest } from 'fastify';
import { authenticate, requireAdmin, roleOf, userIdOf } from '../lib/auth';
import { one, q } from '../lib/db';
import { viewCtxFor, hideAdult, seriesVisible, visibleBookFile, type ViewCtx } from '../lib/visibility';
import { engineStatus, pickSize, removeEngine, startDownload, stopEngine } from '../lib/translate/engine';
import type { EngineSize } from '../lib/translate/pin';
import { readerLang } from '../lib/translate/pages';
import { RENDER_VERSION } from '../lib/translate/render';
import {
  aheadOf, cancelAhead, clearQueue, engineKey, pagesWanted, queueAhead, queueProblem, requestPages, resumeQueue, translateOn,
} from '../lib/translate/queue';
import { wakeVisionWait } from '../lib/translate/visionRetry';
import { openVisionRow, sealVisionKey, storedVisionRow, visionSettings } from '../lib/translate/visionSettings';
import { healthClearsRejection, healthOnGet, helperHealth, planVisionSave, visionView } from './translateVision';

/**
 * Translated pages (v0.85.0, opt-in): a member's reader asks for a chapter's pages in their language and reads which
 * are ready; the admin downloads, removes and switches the engine. Until the engine is downloaded and the switch is on,
 * every answer here is "off" and nothing runs.
 */

const vc = (req: FastifyRequest): ViewCtx => (req as any).viewCtx as ViewCtx;

/**
 * The installed engine's key when members can translate (the switch is on and the engine downloaded), else null. With a
 * chapter, the key its pages are stored under (the page-vision helper's own when it reads them; queue.ts engineKey).
 */
async function available(bookId?: string, all = false): Promise<string | null> {
  if (!(await translateOn())) return null;
  return engineKey(bookId, all);
}

/** `text=all` (#519): "Also translate text outside speech bubbles", its own translations. Anything else: the default. */
const allText = (v: unknown) => v === 'all';
/** How many chapters one translate-ahead ask may name: "the next 10 unread" with room to spare, never a whole series. */
const AHEAD_PER_ASK = 25;

/** The pages of a chapter not translated yet into `lang` by `key`, from `from` to its end (a failed page counts as not done). */
async function pagesToDo(bookId: string, total: number, lang: string, key: string, from = 1): Promise<number[]> {
  const done = new Set((await q<{ page: number }>(
    `SELECT page FROM page_translations WHERE book_id = $1 AND lang = $2 AND engine = $3 AND status = 'done'`, [bookId, lang, key])).map((r) => r.page));
  const pages: number[] = [];
  for (let p = Math.min(from, total); p >= 1 && p <= total; p++) if (!done.has(p)) pages.push(p);
  return pages;
}

async function bookStatus(bookId: string, lang: string, all = false) {
  const key = await available(bookId, all);
  if (!key) return { available: false, problem: null, pages: {}, failed: [], pending: 0 };
  const rows = await q<{ page: number; status: string; at: string }>(
    `SELECT page, status, (extract(epoch FROM created_at) * 1000)::bigint::text AS at FROM page_translations
      WHERE book_id = $1 AND lang = $2 AND engine = $3`, [bookId, lang, key]);
  const pages: Record<number, string> = {};
  const failed: number[] = [];
  // The stamp is the translation's time and the drawing's version: either changing gives the page a new address, so a
  // reader never keeps an old picture from its cache (the image is cached for a year).
  for (const r of rows) { if (r.status === 'done') pages[r.page] = `${r.at}.${RENDER_VERSION}`; else failed.push(r.page); }
  return { available: true, problem: queueProblem(), pages, failed, pending: pagesWanted(bookId, lang, all) };
}

/**
 * A series' translate-ahead asks (#519) in `lang`: each chapter still waiting, with how many of its pages are translated
 * now, and whether it is the viewer's to cancel. Chapters the viewer cannot open are not listed.
 */
async function aheadStatus(seriesId: string, lang: string, all: boolean, ctx: ViewCtx, uid: string, admin: boolean) {
  if (!(await available())) return { available: false, problem: null, chapters: [] };
  const chapters: { id: string; number: number | null; pages: number; done: number; waiting: number; mine: boolean }[] = [];
  for (const a of aheadOf(seriesId, lang, all)) {
    const b = await visibleBookFile(a.bookId, ctx);
    if (!b) continue;
    // Each chapter's own key: the page-vision helper's pages are stored under theirs.
    const key = await engineKey(a.bookId, all);
    const r = await one<{ n: number; number: number | null }>(
      `SELECT (SELECT count(*)::int FROM page_translations WHERE book_id = $1 AND lang = $2 AND engine = $3 AND status = 'done') AS n,
              (SELECT number FROM lib_books WHERE id = $1) AS number`, [a.bookId, lang, key]);
    chapters.push({ id: a.bookId, number: r?.number == null ? null : Number(r.number), pages: b.pages, done: r?.n ?? 0, waiting: a.waiting, mine: admin || a.by === uid });
  }
  chapters.sort((x, y) => (x.number ?? 0) - (y.number ?? 0));
  return { available: true, problem: queueProblem(), chapters };
}

/**
 * Settings' answer. With `health`, the page-vision helper is asked how it is (by this server, never with its key in the
 * answer) -- only on GET, and only with the engine ready (healthOnGet), so a download's 2 s poll and the answers to
 * PUT, DELETE and download never wait on the helper: their `vision.health` is null.
 */
async function adminStatus(opts: { health?: boolean } = {}) {
  const engine = await engineStatus();
  const cfg = await visionSettings();
  const health = cfg && opts.health && healthOnGet(engine.state) ? await helperHealth(cfg) : null;
  // The helper takes the key it turned down before: the pages it held up go now.
  if (cfg && health && healthClearsRejection(cfg, health)) resumeQueue();
  return { enabled: await translateOn(), ...engine, problem: queueProblem(), vision: visionView(cfg, health, queueProblem()) };
}

export default async function translateRoutes(app: FastifyInstance) {
  app.addHook('preHandler', authenticate);
  app.addHook('preHandler', async (req) => {
    (req as any).viewCtx = await viewCtxFor(userIdOf(req), roleOf(req), { hideAdult: hideAdult(req) });
  });

  /** Whether the reader offers "Translate pages" at all. */
  app.get('/api/translate', async () => ({ available: !!(await available()) }));

  /** Which pages of a chapter are translated into `lang` (a stamp each, for the image URL), which failed, how many wait. */
  app.get('/api/books/:id/translations', async (req, reply) => {
    const { id } = req.params as { id: string };
    const query = req.query as Record<string, string>;
    const lang = readerLang(query.lang);
    if (!lang) return reply.code(400).send({ error: 'bad_lang' });
    // The same gate as the chapter's pages: nothing about a chapter the viewer cannot open.
    if (!(await visibleBookFile(id, vc(req)))) return reply.code(404).send({ error: 'no_book' });
    return bookStatus(id, lang, allText(query.text));
  });

  /** Translate this chapter into `lang` from page `from` on, ahead of anything asked before. */
  app.post('/api/books/:id/translations', async (req, reply) => {
    const { id } = req.params as { id: string };
    const body = (req.body ?? {}) as { lang?: unknown; from?: unknown; text?: unknown };
    const lang = readerLang(body.lang);
    const from = Number(body.from ?? 1);
    if (!lang || !Number.isInteger(from) || from < 1) return reply.code(400).send({ error: 'bad_request' });
    if (!(await visibleBookFile(id, vc(req)))) return reply.code(404).send({ error: 'no_book' });
    const all = allText(body.text);
    const key = await available(id, all);
    if (!key) return reply.code(409).send({ error: 'translate_off' });
    const b = await one<{ pages: number }>('SELECT pages FROM lib_books WHERE id = $1', [id]);
    // Only the pages not translated yet: a chapter read again is not queued, and its reader is not told "Translating…".
    // A page that failed is tried again.
    requestPages(id, lang, await pagesToDo(id, b?.pages ?? 0, lang, key, from), all);
    return reply.code(202).send(await bookStatus(id, lang, all));
  });

  // ---- Translate ahead (#519): chapters of a series, from its page, queued behind every reader ----

  /** This series' chapters waiting to be translated ahead into `lang`, with their progress. */
  app.get('/api/series/:id/translations', async (req, reply) => {
    const { id } = req.params as { id: string };
    const query = req.query as Record<string, string>;
    const lang = readerLang(query.lang);
    if (!lang) return reply.code(400).send({ error: 'bad_lang' });
    if (!(await seriesVisible(id, vc(req)))) return reply.code(404).send({ error: 'no_series' });
    return aheadStatus(id, lang, allText(query.text), vc(req), userIdOf(req), roleOf(req) === 'admin');
  });

  /**
   * Translate these chapters of the series into `lang`, in the order given, behind anything a reader asks for. Only
   * their pages not translated yet are queued; a chapter with none is not queued at all. Explicit: nothing is ever
   * translated ahead unless someone asks here.
   */
  app.post('/api/series/:id/translations', async (req, reply) => {
    const { id } = req.params as { id: string };
    const body = (req.body ?? {}) as { lang?: unknown; books?: unknown; text?: unknown };
    const lang = readerLang(body.lang);
    const books = Array.isArray(body.books) ? body.books : null;
    if (!lang || !books || !books.length || books.length > AHEAD_PER_ASK || !books.every((b) => typeof b === 'string'))
      return reply.code(400).send({ error: 'bad_request' });
    if (!(await seriesVisible(id, vc(req)))) return reply.code(404).send({ error: 'no_series' });
    const all = allText(body.text);
    if (!(await available())) return reply.code(409).send({ error: 'translate_off' });
    const items: { bookId: string; pages: number[] }[] = [];
    let skipped = 0;
    for (const bookId of [...new Set(books as string[])]) {
      // Each chapter through the same gate as its pages, and of THIS series: a book id from elsewhere is not queued.
      const b = await visibleBookFile(bookId, vc(req));
      if (!b || b.series_id !== id) { skipped++; continue; }
      const key = await engineKey(bookId, all);
      if (!key) return reply.code(409).send({ error: 'translate_off' });
      items.push({ bookId, pages: await pagesToDo(bookId, b.pages, lang, key) });
    }
    const already = items.filter((i) => !i.pages.length).length;
    const { queued, full } = queueAhead(items, lang, all, { by: userIdOf(req), seriesId: id });
    if (!queued && full) return reply.code(429).send({ error: 'queue_full' });
    return reply.code(202).send({ ...(await aheadStatus(id, lang, all, vc(req), userIdOf(req), roleOf(req) === 'admin')), queued, already, full, skipped });
  });

  /** Cancel this series' translate-ahead chapters in `lang`: the viewer's own, or everyone's for an admin. */
  app.delete('/api/series/:id/translations', async (req, reply) => {
    const { id } = req.params as { id: string };
    const query = req.query as Record<string, string>;
    const lang = readerLang(query.lang);
    if (!lang) return reply.code(400).send({ error: 'bad_lang' });
    if (!(await seriesVisible(id, vc(req)))) return reply.code(404).send({ error: 'no_series' });
    const admin = roleOf(req) === 'admin';
    const all = allText(query.text);
    const cancelled = cancelAhead(id, lang, all, admin ? null : userIdOf(req));
    return { ...(await aheadStatus(id, lang, all, vc(req), userIdOf(req), admin)), cancelled };
  });

  // ---- Admin -> Settings -> Translate pages ----

  app.get('/api/admin/translate', { preHandler: requireAdmin }, () => adminStatus({ health: true }));

  /** Download the engine in the background (GET shows the progress). `size` overrides the one this machine picks. */
  app.post('/api/admin/translate/download', { preHandler: requireAdmin }, async (req, reply) => {
    const size = (req.body as { size?: unknown } | undefined)?.size;
    if (size !== undefined && size !== 'large' && size !== 'small') return reply.code(400).send({ error: 'bad_size' });
    if ((await engineStatus()).state === 'unsupported') return reply.code(409).send({ error: 'unsupported' });
    startDownload((size as EngineSize | undefined) ?? pickSize());
    return reply.code(202).send(await adminStatus());
  });

  /** Remove the engine's files (and stop it). Translations already made stay, ready if the same engine comes back. */
  app.delete('/api/admin/translate', { preHandler: requireAdmin }, async () => {
    clearQueue();
    await removeEngine();
    return adminStatus();
  });

  /**
   * The one switch (`enabled`; off stops the engine and forgets what was waiting), and the page-vision helper's address
   * and key (`vision: {url, key}`, routes/translateVision.ts planVisionSave). Everything is checked before anything is
   * written. A refusal is a fixed code: never the address or the key.
   */
  app.put('/api/admin/translate', { preHandler: requireAdmin }, async (req, reply) => {
    const body = (req.body ?? {}) as { enabled?: unknown; vision?: unknown };
    const { enabled } = body;
    if (enabled !== undefined && typeof enabled !== 'boolean') return reply.code(400).send({ error: 'bad_request' });
    if (enabled === undefined && body.vision === undefined) return reply.code(400).send({ error: 'bad_request' });
    let vision: { url: string | null; key: string | null } | null = null;
    if (body.vision !== undefined) {
      // The stored key opened, for a save that keeps it (one that won't open must be typed again).
      const plan = planVisionSave(body.vision, openVisionRow(await storedVisionRow()));
      if ('error' in plan) return reply.code(400).send({ error: plan.error });
      vision = plan;
    }
    if (vision) {
      await q('UPDATE server_settings SET translate_vision_url = $1, translate_vision_key = $2, updated_at = now() WHERE id = 1',
        [vision.url, vision.key === null ? null : sealVisionKey(vision.key)]);
      // Pages waiting out a backoff for the old settings are tried with the new ones now.
      wakeVisionWait();
    }
    if (enabled !== undefined) {
      await q('UPDATE server_settings SET translate_pages = $1, updated_at = now() WHERE id = 1', [enabled]);
      if (!enabled) { clearQueue(); stopEngine(); }
    }
    // A turned-down key stopped the queue: the pages still waiting go with the new settings, without a reader asking.
    if (vision) resumeQueue();
    return adminStatus();
  });
}
