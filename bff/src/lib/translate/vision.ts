import type { Region } from './render';

/**
 * The page-vision helper's client (tools/vision-helper, workstream D): a service on a GPU host that finds a page's
 * bubbles, captions and sound effects, reads them, and cleans captions off the art. A page takes two steps:
 *
 *   1. POST /v1/pages?lang=xx with the page image: its regions, each with its reading (`readPage`);
 *   2. after the translation request returns, GET /v1/pages/{id}/patches: the cleaned captions (`fetchPatches`).
 *
 * Every request carries the key as a bearer token. The key, the URL and the helper's own error text never go into an
 * error message here: what the queue records or shows is one of the fixed sentences below and a status code.
 */

export interface VisionConfig { url: string; key: string }

/** A mask as the helper sends it: uncompressed COCO-style alternating counts, row-major, over the whole page. */
export interface Rle { size: [number, number]; counts: number[] }
type Box = [number, number, number, number];

/** One translation unit as the helper found it (tools/vision-helper/vhelper/regions.py `Region`, plus `text`). */
export interface VisionRegion {
  id: string;
  cls: 'bubble' | 'caption' | 'sfx';
  box: Box;
  /** Where the translation may go (the bubble, or the caption's area); none for a sound effect. */
  shape: Rle | null;
  /** The lettering, widened over its outline: what gets erased. */
  ink: Rle;
  /** The text blocks, in reading order. */
  blocks: Box[];
  fill: [number, number, number] | null;
  outline: [number, number, number] | null;
  tilt: number;
  /** The reading; '' for a sound effect. */
  text: string;
}

export interface VisionPage { pageId: string; width: number; height: number; regions: VisionRegion[] }
export interface Patch { regionId: string; x: number; y: number; w: number; h: number; png: Buffer }
/** `loaded_at`: when the model worker started (ISO 8601), or null when none runs. */
export interface VisionHealth { state: string; loaded_at: string | null; pages_served: number; version: string }

/** What a stored region keeps of the helper's: enough to draw from (renderVision.ts) and to match its patch. */
export interface VisionData {
  id: string;
  cls: VisionRegion['cls'];
  shape?: Rle;
  ink: Rle;
  blocks: Box[];
  fill?: VisionRegion['fill'];
  outline?: VisionRegion['outline'];
  tilt: number;
}

/** The helper can't be reached, or can't take a page now (5xx, 429): the page waits and is tried again. */
export class VisionDown extends Error {
  constructor(detail: string) { super(`the page-vision helper is not answering (${detail})`); this.name = 'VisionDown'; }
}
/** The helper turned the key down (401): nothing is retried until the settings change. */
export class VisionRejected extends Error {
  constructor() { super('helper key rejected'); this.name = 'VisionRejected'; }
}
/**
 * The helper refused this page (400, 413; 422 when its worker ran and could not read it), or answered with something
 * this client does not understand: the page is recorded as failed, never retried as if the helper were down.
 */
export class VisionRefused extends Error {
  constructor(detail: string) { super(`the page-vision helper refused the page (${detail})`); this.name = 'VisionRefused'; }
}

/** The source languages the helper reads (measured for Japanese; the others go through it too, owner 2026-12-09). */
export const VISION_LANGS = new Set(['ja', 'zh', 'ko', 'en']);
export const visionLang = (lang: string) => VISION_LANGS.has(lang.toLowerCase().split(/[-_]/)[0]);

/** Step 1 waits for a cold start (about 15 s measured); step 2 for the helper's own 30 s cleanup wait. */
const READ_TIMEOUT_MS = 120_000;
const PATCH_TIMEOUT_MS = 45_000;
const HEALTH_TIMEOUT_MS = 10_000;
/** The helper's page ids: anything else would need escaping into the path, and is never one of its ids. */
const PAGE_ID = /^[A-Za-z0-9_-]{1,64}$/;

const endpoint = (cfg: VisionConfig, path: string) => `${cfg.url.trim().replace(/\/+$/, '')}${path}`;

async function call(cfg: VisionConfig, path: string, init: RequestInit, timeoutMs: number): Promise<Response> {
  try {
    return await fetch(endpoint(cfg, path), {
      ...init,
      headers: { ...(init.headers as Record<string, string> | undefined), authorization: `Bearer ${cfg.key}` },
      signal: AbortSignal.timeout(timeoutMs),
      redirect: 'error',
    });
  } catch (error) {
    // The cause can name the address; only its kind goes on.
    const name = (error as Error)?.name;
    throw new VisionDown(name === 'TimeoutError' || name === 'AbortError' ? 'timed out' : 'no connection');
  }
}

async function body(r: Response): Promise<unknown> {
  try { return await r.json(); } catch { throw new VisionRefused('not JSON'); }
}

/** The status codes every call treats alike. */
function checkStatus(r: Response): void {
  if (r.status === 401) throw new VisionRejected();
  if (r.status === 429 || r.status >= 500) throw new VisionDown(String(r.status));
}

const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const isBox = (v: unknown): v is Box => Array.isArray(v) && v.length === 4 && v.every(isNum);
const isRgb = (v: unknown) => v === null || (Array.isArray(v) && v.length === 3 && v.every(isNum));
const isRle = (v: unknown): v is Rle => !!v && typeof v === 'object'
  && Array.isArray((v as Rle).size) && (v as Rle).size.length === 2 && (v as Rle).size.every(isNum)
  && Array.isArray((v as Rle).counts) && (v as Rle).counts.every(isNum);

function isRegion(v: unknown): v is VisionRegion {
  const r = v as VisionRegion;
  return !!r && typeof r === 'object' && typeof r.id === 'string' && ['bubble', 'caption', 'sfx'].includes(r.cls)
    && isBox(r.box) && (r.shape === null || r.shape === undefined || isRle(r.shape)) && isRle(r.ink)
    && Array.isArray(r.blocks) && r.blocks.every(isBox) && isRgb(r.fill ?? null) && isRgb(r.outline ?? null)
    && isNum(r.tilt) && typeof r.text === 'string';
}

/** Step 1: the page's regions and readings. `lang` is the source language's base code (`ja`, `zh`, `ko`, `en`). */
export async function readPage(cfg: VisionConfig, bytes: Buffer, lang: string, opts: { timeoutMs?: number } = {}): Promise<VisionPage> {
  const r = await call(cfg, `/v1/pages?lang=${encodeURIComponent(lang)}`, {
    method: 'POST', headers: { 'content-type': 'application/octet-stream' }, body: new Uint8Array(bytes),
  }, opts.timeoutMs ?? READ_TIMEOUT_MS);
  checkStatus(r);
  if (r.status !== 200) throw new VisionRefused(String(r.status));
  const j = await body(r) as { page_id?: unknown; width?: unknown; height?: unknown; regions?: unknown };
  if (typeof j?.page_id !== 'string' || !isNum(j.width) || !isNum(j.height) || !Array.isArray(j.regions) || !j.regions.every(isRegion))
    throw new VisionRefused('unexpected answer');
  return { pageId: j.page_id, width: j.width, height: j.height, regions: j.regions.map((x) => ({ ...x, shape: x.shape ?? null })) };
}

/**
 * Step 2: the page's caption patches, waiting for cleanup to finish. null when they are not coming (the page expired
 * or was dropped, the helper restarted between the steps, cleanup took too long): the page is stored without them.
 */
export async function fetchPatches(cfg: VisionConfig, pageId: string, opts: { timeoutMs?: number } = {}): Promise<Patch[] | null> {
  if (!PAGE_ID.test(pageId)) return null;
  let r: Response;
  try {
    r = await call(cfg, `/v1/pages/${pageId}/patches`, { method: 'GET' }, opts.timeoutMs ?? PATCH_TIMEOUT_MS);
  } catch (error) {
    if (error instanceof VisionDown && error.message.includes('timed out')) return null;
    throw error;
  }
  if (r.status === 404 || r.status === 504) return null;
  checkStatus(r);
  if (r.status !== 200) return null;
  const j = await body(r).catch(() => null) as { patches?: unknown } | null;
  if (!j || !Array.isArray(j.patches)) return null;
  const out: Patch[] = [];
  for (const p of j.patches as Record<string, unknown>[]) {
    if (!p || typeof p.region_id !== 'string' || ![p.x, p.y, p.w, p.h].every((n) => Number.isInteger(n) && (n as number) >= 0)
      || typeof p.png !== 'string') return null;
    const png = Buffer.from(p.png, 'base64');
    if (!png.length) return null;
    out.push({ regionId: p.region_id, x: p.x as number, y: p.y as number, w: p.w as number, h: p.h as number, png });
  }
  return out;
}

/** The helper's state; never starts its models. */
export async function health(cfg: VisionConfig, opts: { timeoutMs?: number } = {}): Promise<VisionHealth> {
  const r = await call(cfg, '/v1/health', { method: 'GET' }, opts.timeoutMs ?? HEALTH_TIMEOUT_MS);
  checkStatus(r);
  if (r.status !== 200) throw new VisionDown(String(r.status));
  return await body(r) as VisionHealth;
}

const median = (v: number[]) => { const s = [...v].sort((a, b) => a - b); return s[s.length >> 1] ?? 12; };

/** Whether a region goes to the translation model: bubbles and captions with a reading; never a sound effect. */
export const translatable = (r: VisionRegion) => r.cls !== 'sfx' && !!r.text.trim();

/**
 * The page's regions as stored (page_translations.regions): today's fields filled from the helper's, so code that
 * reads stored regions still works, and the helper's own under `vision`. `translations` holds one line per
 * translatable region, in order. A sound effect keeps only what the renderer needs to leave it alone.
 */
export function storedRegions(regions: VisionRegion[], translations: string[]): Region[] {
  let next = 0;
  return regions.map((r) => {
    const letter = median(r.blocks.map((b) => Math.min(b[2] - b[0], b[3] - b[1])));
    if (r.cls === 'sfx') {
      return { box: r.box, lines: r.blocks, source: '', text: '', letter,
        vision: { id: r.id, cls: r.cls, ink: r.ink, blocks: r.blocks, tilt: r.tilt } };
    }
    const text = translatable(r) ? translations[next++] ?? '' : '';
    const vision: VisionData = { id: r.id, cls: r.cls, ...(r.shape ? { shape: r.shape } : {}), ink: r.ink, blocks: r.blocks, fill: r.fill, outline: r.outline, tilt: r.tilt };
    return { box: r.box, lines: r.blocks, source: r.text, text, letter, vision };
  });
}
