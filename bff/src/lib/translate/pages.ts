import path from 'node:path';
import { stat } from 'node:fs/promises';
import sharp from 'sharp';
import { one, q } from '../db';
import { cbzPageAt, LIBRARY_ROOT } from '../library';
import { seriesLanguage } from '../seriesLang';
import { bubblesOf, ocrLooksUnreliable } from './bubbles';
import { acquireEngine, translateDir } from './engine';
import { answerSchema, pageText, parseAnswer, systemPrompt, type Name } from './prompt';
import type { Region } from './render';
import { drawTranslated } from './renderVision';
import { storeWithPatches, translateWithHelper } from './pagesVision';
import { VisionDown, type Patch } from './vision';
import { VISION_SUFFIX, visionSettings } from './visionSettings';

/**
 * One page translated: read (OCR), grouped into bubbles, translated with what the chapter and the series already know,
 * and stored as regions (`page_translations`). The picture is drawn from the regions when it is asked for (render.ts),
 * so a translation is paid for once per page and language, and a copy evicted from the image cache costs no model call.
 */

/** Bumped when the prompt or the pipeline changes enough that old translations should not be served as current. */
export const PIPELINE_VERSION = 1;
/** How many bubbles from the chapter's earlier pages go along as context. */
const CONTEXT_LINES = 12;
/** 1024 px read garbled captions best; larger was slower and no better. */
const PAGE_IMAGE_WIDTH = 1024;

const base = (lang: string) => lang.toLowerCase().split(/[-_]/)[0];

/** A reader's language as the app's UI codes it (`en`, `pt-BR`, …): letters and one hyphen, nothing else. */
export const readerLang = (v: unknown): string | null =>
  (typeof v === 'string' && /^[a-zA-Z]{2,3}(-[a-zA-Z0-9]{2,8})?$/.test(v) ? v : null);
const median = (v: number[]) => { const s = [...v].sort((a, b) => a - b); return s[s.length >> 1] ?? 12; };

async function previousLines(bookId: string, pageNo: number, lang: string, engine: string): Promise<Name[]> {
  const rows = await q<{ regions: Region[] | null }>(
    `SELECT regions FROM page_translations WHERE book_id = $1 AND lang = $2 AND engine = $3 AND page < $4 AND status = 'done'
      ORDER BY page DESC LIMIT 3`, [bookId, lang, engine, pageNo]);
  const lines: Name[] = [];
  for (const r of rows.reverse()) for (const g of r.regions ?? []) if (g.text) lines.push({ source: g.source, target: g.text });
  return lines.slice(-CONTEXT_LINES);
}

/**
 * Translates one page into `lang` and stores it. Throws on failure (the queue records it).
 *
 * `all` (#519, opt-in, "Also translate text outside speech bubbles"): the OCR keeps fainter text (ocrCore.ts
 * RELAXED), the model is told that captions, titles and contents pages are text to translate rather than noise, and every
 * region is marked `keep` so the picture also sets the short texts it leaves alone by default (render.ts). The default
 * path is exactly what it was. A page the page-vision helper reads has its captions found either way; there `all` only
 * changes what the model is told, and a sound effect is still never translated.
 */
export async function translatePage(bookId: string, pageNo: number, lang: string, engine: string, all = false): Promise<void> {
  const b = await one<{ file: string; root: string | null; series_id: string; title: string }>(
    `SELECT b.file, b.root, b.series_id, s.title FROM lib_books b JOIN lib_series s ON s.id = b.series_id WHERE b.id = $1`, [bookId]);
  if (!b) throw new Error('the chapter is gone');
  const file = path.join(b.root || LIBRARY_ROOT, b.file);
  const before = await stat(file);
  const page = await cbzPageAt(file, pageNo - 1);
  if (!page) throw new Error('the page is gone');
  const src = (await seriesLanguage(b.series_id)).lang;
  const t0 = Date.now();
  const e = await acquireEngine();
  // The queue keyed this page for the page-vision helper (queue.ts engineKey): it is read there, never by OCR.
  const helper = engine.endsWith(VISION_SUFFIX) ? await visionSettings() : null;
  if (engine.endsWith(VISION_SUFFIX) && !helper) throw new VisionDown('not configured');
  const knownNames = () => q<Name>('SELECT source, target FROM translate_names WHERE series_id = $1 AND lang = $2 ORDER BY at LIMIT 60', [b.series_id, lang]);
  let regions: Region[] = [];
  let patches: Patch[] | null = null;
  let newNames: Name[] = [];
  if (helper) {
    ({ regions, patches, names: newNames } = await translateWithHelper(helper, page.bytes, base(src), lang, e.model,
      async () => ({ title: b.title, sourceLang: src, names: await knownNames(), previous: await previousLines(bookId, pageNo, lang, engine) }), all));
  }
  const bubbles = helper ? [] : bubblesOf((await (all ? e.ocr.read(page.bytes, base(src), undefined, { relaxed: true }) : e.ocr.read(page.bytes, base(src)))).lines, base(src));
  if (bubbles.length) {
    const names = await knownNames();
    const previous = await previousLines(bookId, pageNo, lang, engine);
    // The model looks at the page itself only when the OCR text looks unreliable: a third of the time per page.
    const look = e.model.vision && ocrLooksUnreliable(bubbles, base(src));
    const ctx = { title: b.title, sourceLang: src, names, previous };
    const msg = pageText(bubbles, ctx, look);
    const content = look
      ? [{ type: 'image_url', image_url: { url: `data:image/jpeg;base64,${(await sharp(page.bytes).resize({ width: PAGE_IMAGE_WIDTH, withoutEnlargement: true }).jpeg({ quality: 85 }).toBuffer()).toString('base64')}` } },
        { type: 'text', text: msg }]
      : msg;
    let ans;
    try {
      ans = await e.model.chat(systemPrompt(lang, all), content, answerSchema(bubbles.length));
    } catch (error) {
      if (!look) throw error;
      // Keep only known error text: free-form server errors can echo the page, URLs or credentials.
      const message = error instanceof Error ? error.message : '';
      const reason = /^(?:the translation model answered \d{3}|the translation model gave no answer|fetch failed|The operation was aborted(?: due to timeout)?|This operation was aborted)\b/.exec(message)?.[0] ?? 'model request failed';
      console.warn(`[translate] page image failed; retrying text only: ${reason.slice(0, 200)}`);
      ans = await e.model.chat(systemPrompt(lang, all), pageText(bubbles, ctx, false), answerSchema(bubbles.length));
    }
    const parsed = parseAnswer(ans.text, bubbles.length);
    regions = bubbles.map((bb, i) => ({ box: bb.box, lines: bb.lines, source: bb.text, text: parsed.lines[i], letter: median(bb.lines.map((l) => Math.min(l[2] - l[0], l[3] - l[1]))),
      ...(all ? { keep: true as const } : {}) }));
    newNames = parsed.names;
  }
  // A name keeps the spelling it was first given in this series: the next pages are told it.
  for (const n of newNames) {
    await q(`INSERT INTO translate_names (series_id, lang, source, target) VALUES ($1, $2, $3, $4) ON CONFLICT DO NOTHING`,
      [b.series_id, lang, n.source, n.target]);
  }
  // OCR/model work can outlive a physical page edit. Never publish an old page's translation onto its
  // replacement (a cleanup placeholder or restored original); the next request can translate that copy.
  const after = await stat(file);
  if (after.size !== before.size || after.mtimeMs !== before.mtimeMs || after.ino !== before.ino)
    throw new Error('the chapter changed while its page was being translated');
  if (helper) return storeWithPatches({ bookId, pageNo, lang, engine }, regions, patches, Date.now() - t0);
  await q(
    `INSERT INTO page_translations (book_id, page, lang, engine, status, regions, error, ms, created_at)
     VALUES ($1, $2, $3, $4, 'done', $5, NULL, $6, now())
     ON CONFLICT (book_id, page, lang, engine) DO UPDATE SET status = 'done', regions = EXCLUDED.regions, error = NULL,
       ms = EXCLUDED.ms, created_at = now()`,
    [bookId, pageNo, lang, engine, JSON.stringify(regions), Date.now() - t0]);
}

/** A failed page, kept so the reader stops waiting for it. The next request for the chapter tries it again. */
export async function recordFailure(bookId: string, pageNo: number, lang: string, engine: string, error: string): Promise<void> {
  await q(
    `INSERT INTO page_translations (book_id, page, lang, engine, status, regions, error, ms, created_at)
     VALUES ($1, $2, $3, $4, 'failed', NULL, $5, NULL, now())
     ON CONFLICT (book_id, page, lang, engine) DO UPDATE SET status = 'failed', error = EXCLUDED.error, created_at = now()`,
    [bookId, pageNo, lang, engine, error.slice(0, 300)]);
}

/**
 * A page's done translation into `lang` by `engine`, with its stamp (ms, for the image URL), or null. A page read by the
 * page-vision helper comes with its caption patches (stored with the translation, so the stamp covers them too).
 */
export async function doneTranslation(bookId: string, pageNo: number, lang: string, engine: string): Promise<{ at: string; regions: Region[]; patches: Patch[] } | null> {
  const done = await one<{ at: string; regions: Region[] }>(
    `SELECT (extract(epoch FROM created_at) * 1000)::bigint::text AS at, regions FROM page_translations
      WHERE book_id = $1 AND page = $2 AND lang = $3 AND engine = $4 AND status = 'done'`, [bookId, pageNo, lang, engine]);
  if (!done) return null;
  if (!(done.regions ?? []).some((r) => r.vision)) return { ...done, patches: [] };
  const rows = await q<{ region_id: string; x: number; y: number; w: number; h: number; png: Buffer }>(
    `SELECT region_id, x, y, w, h, png FROM page_translation_patches WHERE book_id = $1 AND page = $2 AND lang = $3 AND engine = $4`,
    [bookId, pageNo, lang, engine]);
  return { ...done, patches: rows.map((p) => ({ regionId: p.region_id, x: p.x, y: p.y, w: p.w, h: p.h, png: p.png })) };
}

/**
 * The translated picture of a done page: its stored regions drawn over the page as stored. A page read by the helper
 * is drawn from its regions and `patches` (renderVision.ts); any other page exactly as render.ts draws it.
 */
export async function drawPage(pageBytes: Buffer, regions: Region[], lang: string, patches: Patch[] = []): Promise<{ buffer: Buffer; contentType: string }> {
  return drawTranslated(pageBytes, regions, patches, lang, path.join(translateDir(), 'pack', 'fonts'));
}
