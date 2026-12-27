import sharp from 'sharp';
import { tx } from '../db';
import type { Engine } from './engine';
import { answerSchema, pageText, parseAnswer, systemPrompt, type Name, type PageContext } from './prompt';
import type { Region } from './render';
import { VisionDown, VisionRejected, fetchPatches, readPage, storedRegions, translatable, type Patch, type VisionConfig } from './vision';
import { noteVisionRejected } from './visionRetry';

/**
 * One page through the page-vision helper (pages.ts translatePage, when the queue's engine key ends in -vision):
 * step 1 reads the page's regions, the translation model is asked for the bubbles' and captions' lines (never a sound
 * effect's), and then step 2 collects the caption patches the helper made meanwhile. Patches that don't come (404, 504,
 * a timeout, the helper gone between the steps) leave the page done without them: those captions are drawn as today.
 */

/** What the helper takes; anything else (AVIF, GIF, an oversized file) is sent as PNG, at the same size. */
const HELPER_FORMATS = new Set(['jpeg', 'png', 'webp']);
const HELPER_MAX_BYTES = 16 * 2 ** 20;

async function helperBytes(bytes: Buffer): Promise<Buffer> {
  const format = (await sharp(bytes).metadata().catch(() => null))?.format;
  if (format && HELPER_FORMATS.has(format) && bytes.length <= HELPER_MAX_BYTES) return bytes;
  const png = await sharp(bytes).png().toBuffer();
  return png.length <= HELPER_MAX_BYTES ? png : sharp(bytes).jpeg({ quality: 92 }).toBuffer();
}

export async function translateWithHelper(
  cfg: VisionConfig, bytes: Buffer, sourceBase: string, lang: string, model: Engine['model'], context: () => Promise<PageContext>,
  all = false,
): Promise<{ regions: Region[]; patches: Patch[] | null; names: Name[] }> {
  const page = await readPage(cfg, await helperBytes(bytes), sourceBase);
  const units = page.regions.filter(translatable);
  let lines: string[] = [];
  let names: Name[] = [];
  if (units.length) {
    // pageText reads only each unit's text; the helper's readings are not OCR's, so the page itself is not sent.
    const bubbles = units.map((r) => ({ box: r.box, vertical: false, text: r.text.trim(), score: 1, lines: r.blocks }));
    const ans = await model.chat(systemPrompt(lang, all), pageText(bubbles, await context(), false), answerSchema(units.length));
    ({ lines, names } = parseAnswer(ans.text, units.length));
  }
  // The translation is paid for by now: a helper gone between the steps, or a key turned down meanwhile, costs the
  // patches, not the page. A turned-down key is noted for the queue, so the next page waits as "helper key rejected".
  const patches = page.regions.some((r) => r.cls === 'caption')
    ? await fetchPatches(cfg, page.pageId).catch((e: unknown) => {
      if (e instanceof VisionDown) return null;
      if (e instanceof VisionRejected) { noteVisionRejected(cfg); return null; }
      throw e;
    })
    : [];
  const ids = new Set(page.regions.map((r) => r.id));
  return { regions: storedRegions(page.regions, lines), patches: patches?.filter((p) => ids.has(p.regionId)) ?? null, names };
}

/** The page's translation and its patches, as one: a page translated again keeps none of its old patches. */
export async function storeWithPatches(
  key: { bookId: string; pageNo: number; lang: string; engine: string }, regions: Region[], patches: Patch[] | null, ms: number,
): Promise<void> {
  const { bookId, pageNo, lang, engine } = key;
  await tx(async (qq) => {
    await qq(
      `INSERT INTO page_translations (book_id, page, lang, engine, status, regions, error, ms, created_at)
       VALUES ($1, $2, $3, $4, 'done', $5, NULL, $6, now())
       ON CONFLICT (book_id, page, lang, engine) DO UPDATE SET status = 'done', regions = EXCLUDED.regions, error = NULL,
         ms = EXCLUDED.ms, created_at = now()`,
      [bookId, pageNo, lang, engine, JSON.stringify(regions), ms]);
    await qq('DELETE FROM page_translation_patches WHERE book_id = $1 AND page = $2 AND lang = $3 AND engine = $4', [bookId, pageNo, lang, engine]);
    for (const p of patches ?? []) {
      await qq(
        `INSERT INTO page_translation_patches (book_id, page, lang, engine, region_id, x, y, w, h, png)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10) ON CONFLICT DO NOTHING`,
        [bookId, pageNo, lang, engine, p.regionId, p.x, p.y, p.w, p.h, p.png]);
    }
  });
}
