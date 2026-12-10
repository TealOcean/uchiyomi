import sharp from 'sharp';
import { setImmediate as yieldRegion } from 'node:timers/promises';
import type { SKRSContext2D } from '@napi-rs/canvas';
import {
  backgroundOf, FONTS, fontFor, normalizeBox, prepareTranslation, renderPage, sizeFloor,
  type GroupReport, type Mask, type Region,
} from './render';
import type { Patch, Rle } from './vision';
import {
  areaBounds, canvasFor, captionBox, captionStyle, drawLettering, freeArea, intersects, layout, rotatedBounds,
  sourceLettering, PIXEL_BUDGET, type Area, type Laid, type LayoutOpts, type Style, type Measurements,
} from './letter';
import { letteringFamilies } from './fonts';

/** Helper pages use canvas over the prepared art. Bubbles retain BLOCK_PAD erasure and fit their shape;
 * patched captions keep source styling, and missing/unfitting areas get a plain canvas box. */

/** Pixels a bubble's text-block boxes are widened by before they are erased (see renderVisionPage). */
export const BLOCK_PAD = 3;
/**
 * Bubble text may shrink below the page's size floor to this fraction of it before the bubble is boxed (owner,
 * 2026-12-09: "option 3", a slightly smaller size inside the bubble beats a box or text over the outline).
 */
export const BUBBLE_FLOOR_SCALE = 0.85;
/** A bubble's fallback inner margin in px, used only when its 6% margin cannot hold the text (fix-b1c). */
export const TIGHT_MARGIN = 2;
/**
 * Before a bubble is boxed, its letters may cross the outline by this many px (owner, 2026-12-10: "Go with 6 px"): 6 px
 * on a 1400×2000 page, in proportion elsewhere. Those letters get a bubble-coloured stroke so they read over the line.
 */
export const outlineOverlap = (floor: number) => Math.max(2, Math.round(0.3 * floor));

/** The union of every region's shape, filled run by run from the RLE (row-major, odd runs set), never pixel by pixel. */
function shapesOf(regions: Region[], W: number, H: number): Uint8Array {
  const out = new Uint8Array(W * H);
  for (const r of regions) {
    const m = r.vision?.shape;
    // The same validity rule as decodeRle: a shape it would refuse is not drawn, so it is no obstacle either.
    if (!m || m.size[0] !== H || m.size[1] !== W || !m.counts.every((n) => Number.isInteger(n) && n >= 0)
      || m.counts.reduce((a, n) => a + n, 0) !== out.length) continue;
    for (let i = 0, k = 0; i < m.counts.length; k += m.counts[i], i++) if (i % 2) out.fill(1, k, k + m.counts[i]);
  }
  return out;
}

/** `shape` grown by `d` px (a square), never into a pixel `blocked` says belongs to another region's shape. */
function dilate(shape: Uint8Array, W: number, H: number, d: number, blocked: Uint8Array, [x0, y0, x1, y1]: Region['box']): Uint8Array {
  // [x0, y0, x1, y1]: the shape's bounds, inclusive; every loop stays within them grown by d.
  const out = new Uint8Array(W * H), row = new Uint8Array(W * H);
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) if (shape[y * W + x])
    for (let u = Math.max(0, x - d); u <= Math.min(W - 1, x + d); u++) row[y * W + u] = 1;
  for (let y = y0; y <= y1; y++) for (let x = Math.max(0, x0 - d); x <= Math.min(W - 1, x1 + d); x++) if (row[y * W + x])
    for (let v = Math.max(0, y - d); v <= Math.min(H - 1, y + d); v++) out[v * W + x] = 1;
  for (let y = Math.max(0, y0 - d); y <= Math.min(H - 1, y1 + d); y++) for (let x = Math.max(0, x0 - d); x <= Math.min(W - 1, x1 + d); x++) {
    const k = y * W + x; if (out[k] && blocked[k] && !shape[k]) out[k] = 0;
  }
  return out;
}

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

/** Square erosion keeps text away from every edge and hole, by 6% of the shorter dimension (at least 2px), or by
 * `fixed` px when given. */
function maskOf(shape: Uint8Array, W: number, H: number, fixed?: number, within?: Region['box']): Mask | null {
  // `within`: the caller knows every set pixel lies in this box, so the bounds scan skips the rest of the page.
  const [sx0, sy0, sx1, sy1] = within ?? [0, 0, W - 1, H - 1];
  let x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (let y = Math.max(0, sy0); y <= Math.min(H - 1, sy1); y++) for (let x = Math.max(0, sx0); x <= Math.min(W - 1, sx1); x++) {
    if (!shape[y * W + x]) continue;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  if (x1 < 0) return null;
  const w = x1 - x0 + 1, h = y1 - y0 + 1;
  const margin = fixed ?? Math.max(2, Math.round(Math.min(w, h) * 0.06));
  const stride = w + 1, sums = new Uint32Array(stride * (h + 1));
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
    sums[(y + 1) * stride + x + 1] = (shape[(y0 + y) * W + x0 + x] ? 1 : 0)
      + sums[y * stride + x + 1] + sums[(y + 1) * stride + x] - sums[y * stride + x];
  const inside = new Uint8Array(w * h);
  let mx0 = w, my0 = h, mx1 = -1, my1 = -1, sx = 0, sy = 0, n = 0;
  for (let y = margin; y < h - margin; y++) for (let x = margin; x < w - margin; x++) {
    const l = x - margin, r = x + margin + 1, t = y - margin, b = y + margin + 1;
    if (sums[b * stride + r] - sums[t * stride + r] - sums[b * stride + l] + sums[t * stride + l] !== (2 * margin + 1) ** 2) continue;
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
 * caption, with canvas geometry.
 */
export async function renderVisionPage(bytes: Buffer, regions: Region[], patches: Patch[], lang: string, fontDir: string, report?: GroupReport[]): Promise<Drawn> {
  const meta = await sharp(bytes).metadata();
  const W = meta.width ?? 0, H = meta.height ?? 0;
  const format = meta.format === 'png' ? 'png' : meta.format === 'webp' ? 'webp' : 'jpeg';
  const page = await sharp(bytes).removeAlpha().toColourspace('srgb').raw().toBuffer();
  const floor = sizeFloor(W, H);
  let blocked: Uint8Array | undefined;
  const measurements: Measurements = new Map();
  const cjk = fontFor(lang) === FONTS.cjk;
  // Chosen per text: a text with letters the bundled face lacks letters wholly in Comic Neue (I3).
  const fontOf = (kind: 'dialogue' | 'caption') =>
    letteringFamilies(kind, lang, fontDir).map((family) => JSON.stringify(family)).join(', ');
  // The group's first lettering family, as reported (GroupReport.font).
  const primaryOf = (faces: string): string => JSON.parse(faces.split(', ')[0]);
  const bubbles: { laid: Laid; style: Style; font: string; entry: GroupReport }[] = [];
  const captions: { r: Region; pasted: boolean; patch?: Patch }[] = [];
  // `free`: the source is already erased (a bubble's ink) or covered (a pasted patch), so the box need not cover it.
  const boxes: { r: Region; text: string; dark: boolean; bg: [number, number, number]; opts: LayoutOpts; font: string; entry: GroupReport; free?: boolean }[] = [];
  const drawn: Region['box'][] = [];
  const entryFor = (r: Region, text: string, dark: boolean): GroupReport => ({
    n: 1, boxes: r.vision?.blocks ?? r.lines ?? [r.box], source: r.source, text, letter: r.letter, dark,
    outcome: 'boxed', mask: null, paint: null, room: null, size: null, glyphPx: null, textRect: null, wrap: null,
  });

  for (const r of regions) {
    await yieldRegion();
    const v = r.vision;
    const text = prepareTranslation(r.text, lang).trim();
    if (v?.cls === 'sfx' || !text) continue;
    if (!v) {
      const bg = backgroundOf({ data: page, W, H }, normalizeBox(r.box, W, H)), faces = fontOf('caption');
      boxes.push({ r, text, bg: bg.rgb, dark: bg.dark, font: faces, entry: { ...entryFor(r, text, bg.dark), font: primaryOf(faces) },
        opts: { measurements, font: faces, start: Math.max(floor, r.letter), max: Math.max(floor, r.letter), floor, cjk, outline: 0 } });
      continue;
    }
    if (v.cls === 'caption') {
      captions.push({ r, pasted: false });
      continue;
    }
    // A bubble: set inside its shape, or, when the shape is missing or holds the text nowhere, in today's caption box.
    const shape = decodeRle(v.shape, W, H);
    const mask = shape && maskOf(shape, W, H);
    const ink = decodeRle(v.ink, W, H);
    // The bubble's background: the middle colour of its shape away from the lettering.
    const hist = [new Uint32Array(256), new Uint32Array(256), new Uint32Array(256)];
    let n = 0;
    for (let k = 0; k < W * H; k++) {
      if (!shape?.[k] || ink?.[k]) continue;
      for (let c = 0; c < 3; c++) hist[c][page[k * 3 + c]]++;
      n++;
    }
    const bg = (n ? hist.map((h) => histMedian(h, n)) : shape ? [255, 255, 255]
      : backgroundOf({ data: page, W, H }, normalizeBox(r.box, W, H)).rgb) as [number, number, number];
    const dark = lum(bg[0], bg[1], bg[2]) < 110;
    const { size: start } = sourceLettering(v.blocks, Array.from(r.source.replace(/\s/gu, '')).length, floor,
      ink ? { inside: ink, W, H } : null);
    const outlineWidth = (size: number) => v.outline ? Math.max(2, Math.round(0.12 * size)) : 0;
    const dialogue = fontOf('dialogue');
    const opts: LayoutOpts = { measurements, font: dialogue, start, max: 1.5 * start, floor, cjk, outline: outlineWidth };
    const entry = entryFor(r, text, dark);
    entry.font = primaryOf(dialogue);
    if (!shape) { boxes.push({ r, text, bg, dark, opts, font: dialogue, entry }); continue; }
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
    // Bubbles shrink to their floor (not start/2): a smaller size inside the shape beats a box. When the 6% margin refuses
    // the source size, a tight mask (TIGHT_MARGIN px, plus each line's outline and antialias padding) is tried too, and
    // the larger fitting size wins (the 6% margin on a tie). It is tried whenever the 6% margin stops below the growth cap.
    // Each line's own rect (with its outline and antialias padding) must lie inside the mask on every row it covers, so
    // the letters stay inside the bubble. The whole text block's rectangle is not checked: an oval always clips its
    // corners while every letter is inside. Bubbles may go down to BUBBLE_FLOOR_SCALE of the page's floor.
    // When nothing fits centred, other centres inside the same mask are tried, in both the 6% and the tight mask, never
    // another bubble's shape (fix-b1d; owner, 2026-12-10: the tight-mask search too).
    const fitOpts = { ...opts, floor: Math.max(12, Math.round(BUBBLE_FLOOR_SCALE * floor)), shrinkToFloor: true,
      offCentre: true };
    const inShape = (l: Laid) => l.fits;
    let laid = mask ? layout(text, { kind: 'mask', ...mask }, fitOpts) : null;
    let used = mask;
    if (laid && !inShape(laid)) laid = null;
    if (mask && (!laid || laid.size < opts.max)) {
      const tight = maskOf(shape, W, H, TIGHT_MARGIN);
      const near = tight && layout(text, { kind: 'mask', ...tight }, fitOpts);
      if (near && inShape(near) && (!laid || near.size > laid.size)) { laid = near; used = tight; }
    }
    // Last try before a box: letters may cross the outline by outlineOverlap(floor) px, never into another region's shape.
    let overlap = false;
    if (mask && !laid?.fits) {
      // Every region's shape, built once per page from the runs (no per-pixel pass); dilate skips the bubble's own.
      blocked ??= shapesOf(regions, W, H);
      const d = outlineOverlap(floor), b: Region['box'] = [mask.x0, mask.y0, mask.x0 + mask.w - 1, mask.y0 + mask.h - 1];
      const wide = maskOf(dilate(shape, W, H, d, blocked, b), W, H, TIGHT_MARGIN, [b[0] - d, b[1] - d, b[2] + d, b[3] + d]);
      const over = wide && layout(text, { kind: 'mask', ...wide }, fitOpts);
      if (over && inShape(over)) { laid = over; used = wide; overlap = true; }
    }
    if (used) entry.mask = { bounds: used.bounds,
      centroidInside: !!used.inside[(Math.round(used.cy) - used.y0) * used.w + Math.round(used.cx) - used.x0] };
    if (!used || !laid?.fits) { boxes.push({ r, text, bg, dark, opts, font: dialogue, entry, free: true }); continue; }
    // Keep the helper's colour only with a luminance gap of at least 60/255.
    const fill: Style['fill'] = v.fill && Math.abs(lum(...v.fill) - lum(...bg)) >= 60 ? v.fill : dark ? [255, 255, 255] : [0, 0, 0];
    Object.assign(entry, { outcome: laid.size < start ? 'scaled' : 'fit', room: [used.bounds[2] - used.bounds[0], used.bounds[3] - used.bounds[1]],
      size: laid.size, glyphPx: laid.size, textRect: laid.rect, wrap: cjk ? 'char' : 'word',
      breaks: cjk ? undefined : midWordBreaks(text, laid.lines) });
    if (overlap) entry.overlap = true;
    bubbles.push({ laid, style: overlap ? { fill, outline: v.outline ?? bg, outlineWidth: Math.max(outlineWidth(laid.size), 2, Math.round(0.12 * laid.size)) }
      : { fill, outline: v.outline ?? null, outlineWidth: outlineWidth(laid.size) }, font: dialogue, entry });
  }
  // All bubble erasure precedes patch pasting; all patches precede canvas lettering.
  for (const c of captions) {
    c.patch = patches.find((p) => p.regionId === c.r.vision!.id);
    c.pasted = c.patch ? await pastePatch(page, W, H, c.patch) : false;
  }
  if (!bubbles.length && !captions.length && !boxes.length) return { buffer: bytes, contentType: `image/${format}` };
  // Layout can yield; borrow pooled canvases only after all draw commands are ready.
  const commands: { bounds: Region['box']; draw: (ctx: SKRSContext2D) => void }[] = [];
  for (const { laid, style, font, entry } of bubbles) {
    commands.push({ bounds: laid.rect, draw: (ctx) => drawLettering(ctx, laid, style, font, 0, measurements) });
    drawn.push(laid.rect);
    report?.push(entry);
  }
  // storedRegions preserves the helper's panel-aware page reading order.
  for (const { r, pasted, patch } of captions) {
    await yieldRegion();
    const v = r.vision!, text = prepareTranslation(r.text, lang).trim();
    const anchor = normalizeBox(r.box, W, H);
    const bg = backgroundOf({ data: page, W, H }, anchor);
    const patchArea = patch ? normalizeBox([patch.x, patch.y, patch.x + patch.w, patch.y + patch.h], W, H) : anchor;
    const luminance = new Uint32Array(256); let n = 0;
    for (let y = patchArea[1]; y < patchArea[3]; y++) for (let x = patchArea[0]; x < patchArea[2]; x++) {
      const k = (y * W + x) * 3;
      luminance[Math.round(lum(page[k], page[k + 1], page[k + 2]))]++; n++;
    }
    const dark = histMedian(luminance, n) < 110;
    const ink = decodeRle(v.ink, W, H);
    const { vertical, size: start } = sourceLettering(v.blocks, Array.from(r.source.replace(/\s/gu, '')).length, floor,
      ink ? { inside: ink, W, H } : null);
    const faces = fontOf('caption');
    const opts: LayoutOpts = { measurements, font: faces, start, max: 1.5 * start, floor, cjk, tilt: v.tilt,
      outline: (size) => captionStyle(v.fill, v.outline, size, dark).outlineWidth };
    const entry = entryFor(r, text, dark);
    entry.font = primaryOf(faces);
    // Touching boxes are not an overlap (I5): normalizeBox rounds decimal edges outward, so every obstacle gives up 1 px.
    const inset = (b: Region['box']): Region['box'] => [b[0] + 1, b[1] + 1, b[2] - 1, b[3] - 1];
    const others = regions.filter((other) => other !== r).map((other) => inset(normalizeBox(other.box, W, H)));
    const lettered = drawn.map(inset), obstacles = [...others, ...lettered];
    let best: { laid: Laid; area: Area; rect: Region['box'] } | undefined;
    if (pasted) {
      const shape = decodeRle(v.shape, W, H);
      const area = shape ? captionArea(shape, W, H) : { kind: 'rect' as const, box: anchor };
      const bounds = area && areaBounds(area);
      const needed = vertical && bounds ? layout(text, { kind: 'rect', box: [0, 0, W, bounds[3] - bounds[1]] },
        { ...opts, max: start, floor: start }).width : undefined;
      // The caption's own area is always available (I5): neighbours count only against the text's part outside it, and
      // drawn lettering counts everywhere.
      const own = area && areaBounds(area);
      const clashes = (rect: Region['box']) => lettered.some((b) => intersects(rect, b)) || !!own && outside(rect, own)
        .some((part) => others.some((b) => intersects(part, b)));
      if (area) for (const free of freeArea(area, vertical, obstacles, W, H, () => !!best && best.laid.size >= start, 8, needed)) {
        const laid = layout(text, free, opts), rect = rotatedBounds(laid.rect, v.tilt);
        if (!laid.fits || rect[0] < 0 || rect[1] < 0 || rect[2] > W || rect[3] > H || clashes(rect)) continue;
        if (!best || laid.size > best.laid.size) best = { laid, area: free, rect };
      }
    }
    if (best) {
      const laid = best.laid;
      commands.push({ bounds: best.rect, draw: (ctx) => drawLettering(ctx, laid,
        captionStyle(v.fill, v.outline, laid.size, dark), faces, v.tilt, measurements) });
      drawn.push(best.rect);
      const room = areaBounds(best.area);
      Object.assign(entry, { outcome: 'art', room: [room[2] - room[0], room[3] - room[1]], size: best.laid.size,
        glyphPx: best.laid.size, textRect: best.rect, wrap: cjk ? 'char' : 'word' });
      report?.push(entry);
    } else boxes.push({ r, text, bg: bg.rgb, dark: bg.dark, opts, font: faces, entry, free: pasted });
  }
  // Fallback boxes are last; they grow around the source and avoid every earlier claim.
  // Box fills are painted first and every region's text after them, so no fill covers any letters (owner,
  // 2026-12-10: lost text); a box's own text comes last.
  const lettering = commands.splice(0), boxText: typeof commands = [];
  for (const { r, text, bg, dark, opts, font, entry, free } of boxes) {
    await yieldRegion();
    const obstacles = [...regions.filter((other) => other !== r).map((other) => normalizeBox(other.box, W, H)), ...drawn];
    const box = captionBox(text, normalizeBox(r.box, W, H), obstacles, W, H, opts, free);
    const [x0, y0, x1, y1] = box.area, radius = Math.round(Math.min(x1 - x0, y1 - y0) * 0.18);
    commands.push({ bounds: [x0, y0, x1, y1], draw: (ctx) => {
      ctx.fillStyle = `rgb(${bg.join(',')})`;
      ctx.beginPath(); ctx.roundRect(x0, y0, x1 - x0, y1 - y0, radius); ctx.fill();
    } });
    boxText.push({ bounds: box.laid.rect, draw: (ctx) =>
      drawLettering(ctx, box.laid, { fill: dark ? [255, 255, 255] : [0, 0, 0], outline: null, outlineWidth: 0 }, font, 0, measurements) });
    drawn.push(box.area, box.laid.rect);
    Object.assign(entry, { dark, paint: box.area, room: [box.inner[2] - box.inner[0], box.inner[3] - box.inner[1]],
      size: box.laid.size, glyphPx: box.laid.size, textRect: box.laid.rect, wrap: cjk ? 'char' : 'word',
      breaks: cjk ? undefined : midWordBreaks(text, box.laid.lines) });
    report?.push(entry);
  }
  commands.push(...lettering, ...boxText);
  // Tiles handle long strips and wide scans under the same pool budget. No await while borrowed.
  const tileW = Math.min(W, 4096), tileH = Math.min(16384, Math.floor(PIXEL_BUDGET / (4 * tileW)));
  for (let y = 0; y < H; y += tileH) for (let x = 0; x < W; x += tileW) {
    const w = Math.min(tileW, W - x), h = Math.min(tileH, H - y);
    const visible = commands.filter((command) => intersects(command.bounds, [x - 1, y - 1, x + w + 1, y + h + 1]));
    if (!visible.length) continue;
    const ctx = canvasFor(w, h).getContext('2d');
    ctx.translate(-x, -y);
    for (const command of visible) command.draw(ctx);
    const data = ctx.getImageData(0, 0, w, h).data;
    blend(page, W, H, Buffer.from(data.buffer, data.byteOffset, data.byteLength), w, h, x, y);
    await yieldRegion();
  }
  const output = sharp(page, { raw: { width: W, height: H, channels: 3 } });
  const buffer = await (format === 'png' ? output.png() : format === 'webp' ? output.webp({ quality: 88 }) : output.jpeg({ quality: 88, mozjpeg: true })).toBuffer();
  return { buffer, contentType: `image/${format}` };
}

/**
 * Line breaks inside a word of `text`, found by matching the laid lines' words back to the text's words, and how many
 * of them draw no hyphen at the line's end. A word may be broken across several lines (fix-b2a). Counts toward the unsafe
 * side: a line end that matches nothing, or a break right after the word's own hyphen, counts as a bare break.
 */
export function midWordBreaks(text: string, lines: string[]): { midWord: number; bare: number } {
  const words = text.trim().split(/\s+/u).filter(Boolean);
  let midWord = 0, bare = 0, w = 0, offset = 0;
  for (const [n, line] of lines.entries()) {
    const parts = line.split(' ').filter(Boolean);
    for (const [j, part] of parts.entries()) {
      const rest = words[w]?.slice(offset) ?? '', end = j === parts.length - 1 && n < lines.length - 1;
      if (part === rest) { w++; offset = 0; continue; }
      // A drawn hyphen is one the word does not have at this point.
      const hyphen = part.endsWith('-') && !rest.startsWith(part) && rest.startsWith(part.slice(0, -1));
      const piece = hyphen ? part.slice(0, -1) : part;
      if (piece && piece.length < rest.length && rest.startsWith(piece)) {
        offset += piece.length;
        midWord++; if (!hyphen || !end) bare++;
        continue;
      }
      if (end) { midWord++; bare++; }
      w++; offset = 0;
    }
  }
  return { midWord, bare };
}

/** The parts of `rect` outside `own`: up to four strips (left, right, above, below). */
function outside(rect: Region['box'], own: Region['box']): Region['box'][] {
  const [l, t, r, b] = rect, top = Math.max(t, own[1]), bottom = Math.min(b, own[3]);
  return ([[l, t, r, Math.min(b, own[1])], [l, Math.max(t, own[3]), r, b],
    [l, top, Math.min(r, own[0]), bottom], [Math.max(l, own[2]), top, r, bottom]] as Region['box'][])
    .filter((p) => p[2] > p[0] && p[3] > p[1]);
}

/** Crop a caption's own mask without the bubble-only erosion in maskOf. */
function captionArea(shape: Uint8Array, W: number, H: number): Area | null {
  let x0 = W, y0 = H, x1 = 0, y1 = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (shape[y * W + x]) {
    x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x + 1); y1 = Math.max(y1, y + 1);
  }
  if (x1 <= x0 || y1 <= y0) return null;
  const w = x1 - x0, h = y1 - y0, inside = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) inside.set(shape.subarray((y0 + y) * W + x0, (y0 + y) * W + x1), y * w);
  return { kind: 'mask', x0, y0, w, h, inside };
}

/** Pastes a caption's cleanup patch (PNG, alpha = the lettering's mask). False when it is not a usable patch. */
async function pastePatch(page: Buffer, W: number, H: number, p: Patch): Promise<boolean> {
  const img = await sharp(p.png).toColourspace('srgb').ensureAlpha().raw().toBuffer({ resolveWithObject: true }).catch(() => null);
  if (!img || img.info.channels !== 4 || img.info.width !== p.w || img.info.height !== p.h || p.x >= W || p.y >= H) return false;
  blend(page, W, H, img.data, img.info.width, img.info.height, p.x, p.y);
  return true;
}
