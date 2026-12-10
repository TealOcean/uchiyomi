import sharp from 'sharp';
import {
  centredRect, fitText, FONTS, fontFor, innerRect, prepareTranslation, registerFonts, renderPage, sizeFloor, textRooms,
  type GroupReport, type Mask, type Region,
} from './render';
import type { Patch, Rle } from './vision';

/**
 * Translated pages drawn from the page-vision helper's regions (workstream D; the regions come from pagesVision.ts).
 * The minimum to go live before caption lettering (workstream E):
 *
 * - a bubble: its lettering (`ink`, and everything inside its text blocks' boxes widened by BLOCK_PAD) is erased to
 *   the bubble's own background, inside its `shape` only, and the English
 *   is set inside the shape with render.ts's rooms and text fitting. No flood fill: the shape is the helper's mask. A
 *   translation that fits nowhere in the shape at the size floor goes in today's caption box instead;
 * - a caption with a cleanup patch: the patch is pasted, then the English goes in today's plain caption box;
 * - a caption without a patch (none was made, or it never came): drawn exactly as render.ts draws it today;
 * - a sound effect: left as drawn.
 *
 * The helper's `fill`, `outline` and `tilt` are kept on the stored region for workstream E's lettering; this module
 * does not draw with them. Text colour follows the background, as render.ts does.
 */

/** Pixels a bubble's text-block boxes are widened by before they are erased (see renderVisionPage). */
export const BLOCK_PAD = 3;

const lum = (r: number, g: number, b: number) => 0.299 * r + 0.587 * g + 0.114 * b;

/** A helper mask over the page, or null when it is not one (wrong size, counts not covering the page). */
export function decodeRle(m: Rle | undefined, W: number, H: number): Uint8Array | null {
  if (!m || m.size[0] !== H || m.size[1] !== W) return null;
  const out = new Uint8Array(W * H);
  let k = 0;
  for (let i = 0; i < m.counts.length; i++) {
    const n = m.counts[i];
    if (!Number.isInteger(n) || n < 0 || k + n > out.length) return null;
    if (i % 2) out.fill(1, k, k + n);
    k += n;
  }
  return k === out.length ? out : null;
}

/** The middle value of a channel histogram. */
function histMedian(h: Uint32Array, n: number): number {
  let seen = 0;
  for (let v = 0; v < 256; v++) { seen += h[v]; if (seen * 2 > n) return v; }
  return 255;
}

/** A shape as render.ts's rooms read it: shrunk by a pixel so the outline stays crisp, as its flood fill's mask is. */
function maskOf(shape: Uint8Array, W: number, H: number): Mask | null {
  let x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    if (!shape[y * W + x]) continue;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  if (x1 < 0) return null;
  const w = x1 - x0 + 1, h = y1 - y0 + 1;
  const at = (x: number, y: number) => x >= 0 && y >= 0 && x < W && y < H && shape[y * W + x] === 1;
  const inside = new Uint8Array(w * h);
  let mx0 = w, my0 = h, mx1 = -1, my1 = -1, sx = 0, sy = 0, n = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const gx = x0 + x, gy = y0 + y;
    if (!at(gx, gy) || !at(gx - 1, gy) || !at(gx + 1, gy) || !at(gx, gy - 1) || !at(gx, gy + 1)) continue;
    inside[y * w + x] = 1;
    sx += x; sy += y; n++;
    if (x < mx0) mx0 = x; if (x > mx1) mx1 = x; if (y < my0) my0 = y; if (y > my1) my1 = y;
  }
  if (!n) return null;
  return { inside, x0, y0, w, h, bounds: [x0 + mx0, y0 + my0, x0 + mx1 + 1, y0 + my1 + 1], cx: x0 + sx / n, cy: y0 + sy / n };
}

/** Lays an RGBA bitmap over the page's RGB pixels at (left, top), cropped to the page. */
function blend(page: Buffer, W: number, H: number, src: Buffer, sw: number, sh: number, left: number, top: number): void {
  for (let y = Math.max(0, -top); y < sh && top + y < H; y++) {
    for (let x = Math.max(0, -left); x < sw && left + x < W; x++) {
      const s = (y * sw + x) * 4, a = src[s + 3];
      if (!a) continue;
      const d = ((top + y) * W + left + x) * 3;
      for (let c = 0; c < 3; c++) page[d + c] = Math.round((src[s + c] * a + page[d + c] * (255 - a)) / 255);
    }
  }
}

type Drawn = { buffer: Buffer; contentType: string };

/**
 * A stored page's translated copy: drawn from the helper's regions when it has any, else exactly as render.ts draws it
 * (pages read by OCR, stored before the helper). `patches` are the page's stored caption patches.
 */
export function drawTranslated(bytes: Buffer, regions: Region[], patches: Patch[], lang: string, fontDir: string): Promise<Drawn> {
  return regions.some((r) => r.vision) ? renderVisionPage(bytes, regions, patches, lang, fontDir) : renderPage(bytes, regions, lang, fontDir);
}

/**
 * The translated copy of a page read by the helper: `regions` as stored (vision.ts storedRegions), `patches` its caption
 * patches (any may be missing). Returns bytes in the page's own format. With `report`, one entry per drawn bubble and
 * render.ts's entries for the captions.
 */
export async function renderVisionPage(bytes: Buffer, regions: Region[], patches: Patch[], lang: string, fontDir: string, report?: GroupReport[]): Promise<Drawn> {
  await registerFonts(fontDir);
  const meta = await sharp(bytes).metadata();
  const W = meta.width ?? 0, H = meta.height ?? 0;
  const format = meta.format === 'png' ? 'png' : meta.format === 'webp' ? 'webp' : 'jpeg';
  const page = await sharp(bytes).removeAlpha().toColourspace('srgb').raw().toBuffer();
  const floor = sizeFloor(W, H);
  const [, font] = fontFor(lang);
  const cjk = fontFor(lang) === FONTS.cjk;
  let changed = false;

  // What render.ts draws afterwards: captions, and bubbles that fit nowhere in their shape. Everything else goes along
  // with no text, so its box still keeps a growing caption box away (render.ts's neighbours).
  const rest: Region[] = [];
  const onArt = new Set<Region>();
  const later = (r: Region, art: boolean) => { const x = { ...r }; rest.push(x); if (art) onArt.add(x); };

  for (const r of regions) {
    const v = r.vision;
    const text = prepareTranslation(r.text, lang).trim();
    if (!v) { later(r, false); continue; }
    if (v.cls === 'sfx' || !text) { later({ ...r, text: '' }, false); continue; }
    if (v.cls === 'caption') {
      const patch = patches.find((p) => p.regionId === v.id);
      const pasted = patch ? await pastePatch(page, W, H, patch) : false;
      changed ||= pasted;
      later(r, pasted);
      continue;
    }
    // A bubble: set inside its shape, or, when the shape is missing or holds the text nowhere, in today's caption box.
    const shape = decodeRle(v.shape, W, H);
    const mask = shape && maskOf(shape, W, H);
    if (!shape || !mask) { later(r, true); continue; }
    const ink = decodeRle(v.ink, W, H);
    // The bubble's background: the middle colour of its shape away from the lettering.
    const hist = [new Uint32Array(256), new Uint32Array(256), new Uint32Array(256)];
    let n = 0;
    for (let k = 0; k < W * H; k++) {
      if (!shape[k] || ink?.[k]) continue;
      for (let c = 0; c < 3; c++) hist[c][page[k * 3 + c]]++;
      n++;
    }
    const bg = n ? hist.map((h) => histMedian(h, n)) : [255, 255, 255];
    const dark = lum(bg[0], bg[1], bg[2]) < 110;
    const anchor: Region['box'] = v.blocks.length
      ? [Math.min(...v.blocks.map((b) => b[0])), Math.min(...v.blocks.map((b) => b[1])), Math.max(...v.blocks.map((b) => b[2])), Math.max(...v.blocks.map((b) => b[3]))]
      : mask.bounds;
    let best: { area: Region['box']; t: Awaited<ReturnType<typeof fitText>>; w: number; h: number } | undefined;
    for (const area of [...textRooms(mask, anchor, r.letter), innerRect(mask), centredRect(mask, 1), centredRect(mask, 1.5)]) {
      // The room's inner margin, as render.ts measures its rooms.
      const aw = area[2] - area[0], ah = area[3] - area[1];
      const inner = Math.max(2, Math.round(Math.min(aw, ah) * 0.06));
      const w = aw - 2 * inner, h = ah - 2 * inner;
      if (w < 8 || h < 8) continue;
      const t = await fitText(text, dark, font, w, h, r.letter, cjk, floor);
      if (t.fits && (!best || t.size > best.t.size || (t.size === best.t.size && w * h > best.w * best.h))) best = { area, t, w, h };
    }
    if (!best) { later(r, true); continue; }
    // The ink mask can miss lettering the helper read: a whole column, when a sound-effect box elsewhere on the page clips
    // it (the helper keeps sound effects out of the ink), or a mask that comes out thin. Inside the bubble, the text
    // blocks' own boxes are erased too (owner, 2026-12-09), widened by only BLOCK_PAD so art beside the text survives.
    const erase = (k: number) => { page[k * 3] = bg[0]; page[k * 3 + 1] = bg[1]; page[k * 3 + 2] = bg[2]; };
    if (ink) for (let k = 0; k < W * H; k++) if (shape[k] && ink[k]) erase(k);
    for (const b of v.blocks) {
      const x0 = Math.max(0, Math.floor(b[0]) - BLOCK_PAD), y0 = Math.max(0, Math.floor(b[1]) - BLOCK_PAD);
      const x1 = Math.min(W, Math.ceil(b[2]) + BLOCK_PAD), y1 = Math.min(H, Math.ceil(b[3]) + BLOCK_PAD);
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) if (shape[y * W + x]) erase(y * W + x);
    }
    const { area, t } = best;
    const left = area[0] + Math.round((area[2] - area[0] - t.info.width) / 2);
    const top = area[1] + Math.round((area[3] - area[1] - t.info.height) / 2);
    const glyphs = await sharp(t.data).toColourspace('srgb').ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    blend(page, W, H, glyphs.data, glyphs.info.width, glyphs.info.height, left, top);
    changed = true;
    report?.push({
      n: 1, boxes: v.blocks, source: r.source, text, letter: r.letter, dark, outcome: 'fit',
      mask: { bounds: mask.bounds, centroidInside: !!mask.inside[(Math.round(mask.cy) - mask.y0) * mask.w + Math.round(mask.cx) - mask.x0] },
      paint: null, room: [best.w, best.h], size: t.size, glyphPx: t.size,
      textRect: [left, top, left + t.info.width, top + t.info.height], wrap: t.wrap,
    });
    later({ ...r, text: '' }, false);
  }
  // Nothing changed: render.ts draws the stored page itself, so a page of unpatched captions is drawn exactly as today.
  if (!changed) return renderPage(bytes, rest, lang, fontDir, report, { onArt });
  const prepared = await sharp(page, { raw: { width: W, height: H, channels: 3 } }).png({ compressionLevel: 1 }).toBuffer();
  return renderPage(prepared, rest, lang, fontDir, report, { onArt, format });
}

/** Pastes a caption's cleanup patch (PNG, alpha = the lettering's mask). False when it is not a usable patch. */
async function pastePatch(page: Buffer, W: number, H: number, p: Patch): Promise<boolean> {
  const img = await sharp(p.png).toColourspace('srgb').ensureAlpha().raw().toBuffer({ resolveWithObject: true }).catch(() => null);
  if (!img || img.info.channels !== 4 || img.info.width !== p.w || img.info.height !== p.h || p.x >= W || p.y >= H) return false;
  blend(page, W, H, img.data, img.info.width, img.info.height, p.x, p.y);
  return true;
}
