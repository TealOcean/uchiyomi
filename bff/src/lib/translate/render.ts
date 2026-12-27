import path from 'node:path';
import { existsSync } from 'node:fs';
import sharp from 'sharp';
import type { VisionData } from './vision';

/**
 * Translated pages, step 3: the translated copy of a page. Each translated bubble is painted over in the bubble's own
 * colour, in the bubble's own shape, and its translation set inside, fitted to the room there is. The copy keeps the
 * page's size and format, so every reader layout (spreads, split halves, crops, fit) shows it like the original.
 *
 * The shape: a flood fill from the text over pixels of the bubble's colour, stopped by the bubble's outline. What it
 * encloses (the fill plus the strokes of the text inside) is the area painted, which also covers any line the OCR
 * missed. Texts whose fills find the same bubble (a bubble with two lobes, or columns OCR kept apart) are one bubble:
 * painted once, their translations joined in reading order. When the fill runs out of its search window the text is
 * not in a closed bubble (a caption on the art, or a sound effect): a rounded box is painted instead, and a very short
 * one is left alone.
 */

/**
 * Bumped when the drawing changes: it is part of a translated page's image-cache key (routes/images.ts), so a copy drawn
 * by an older version is not served as current. The translations themselves are kept (pages.ts PIPELINE_VERSION).
 * 3: rooms chosen before painting, non-bubble shapes refused, rooms grown from the text, tighter grouping, size floor.
 * 4: helper bubbles also erase their text blocks' boxes, so lettering the ink mask missed doesn't show under the English.
 * 5: helper pages drawn entirely with canvas: bubbles laid out in their shape, captions on the art (workstream E).
 */
export const RENDER_VERSION = 5;

export interface Region {
  box: [number, number, number, number];
  /** OCR line boxes; older stored translations seed from the region box. */
  lines?: Region['box'][];
  /** The translation. */
  text: string;
  /** What OCR read there, and the height of its lettering (its lines' thickness, px). */
  source: string;
  letter: number;
  /**
   * #519, "Also translate text outside speech bubbles": set even when it is short and not in a closed bubble. By default
   * a few characters outside a bubble are taken for a sound effect and left as drawn -- which also left an artbook's
   * two-character name, and a short bubble whose outline the fill leaked through, untranslated. Absent by default.
   */
  keep?: true;
  /** What the page-vision helper found here (vision.ts); absent on pages read by OCR. */
  vision?: VisionData;
}

export type GroupOutcome = 'art' | 'fit' | 'scaled' | 'boxed' | 'no-room' | 'sfx-skip';

/** What happened to one group, in drawing order. Unused drawing measurements are null. */
export interface GroupReport {
  n: number;
  /** The group's source boxes (OCR lines), in page pixels. */
  boxes: Region['box'][];
  source: string;
  text: string;
  letter: number;
  dark: boolean;
  outcome: GroupOutcome;
  mask: { bounds: Region['box']; centroidInside: boolean } | null;
  paint: Region['box'] | null;
  room: [number, number] | null;
  size: number | null;
  glyphPx: number | null;
  textRect: Region['box'] | null;
  wrap: 'word' | 'word-char' | 'char' | null;
  /** Canvas bubbles and boxes: line breaks that fall inside a word, and how many of those draw no hyphen (fix-b1d, fix-b2a). */
  breaks?: { midWord: number; bare: number };
  /** A bubble lettered with its letters allowed past the outline by outlineOverlap(floor) px (owner, 2026-12-10). */
  overlap?: boolean;
  /** Helper pages: the group's first lettering family (Comic Neue when Takezo lacks its letters, I3). */
  font?: string;
}

/** Fonts in the download's fonts/ folder, by the target language's script. */
export const FONTS = {
  latin: ['ComicNeue-Bold.ttf', 'Comic Neue, Noto Sans, Noto Sans SC Bold'],
  any: ['NotoSans.ttf', 'Noto Sans, Noto Sans SC Bold'],
  arabic: ['NotoSansArabic.ttf', 'Noto Sans Arabic, Noto Sans, Noto Sans SC Bold'],
  cjk: ['NotoSansSC.ttf', 'Noto Sans SC, Noto Sans Bold'],
} as const;
export const fontFor = (lang: string) => {
  const b = lang.toLowerCase().split(/[-_]/)[0];
  if (b === 'ar') return FONTS.arabic;
  if (b === 'ja' || b === 'zh') return FONTS.cjk;
  if (b === 'ru') return FONTS.any;
  return FONTS.latin;
};
const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

const fontRegistrations = new Map<string, Promise<void>>();
/** Pango only sees pack fallbacks after fontfile has registered them; Comic Neue alone left hearts in missing-glyph boxes. */
export function registerFonts(fontDir: string): Promise<void> {
  const dir = path.resolve(fontDir);
  let registration = fontRegistrations.get(dir);
  if (!registration) {
    registration = (async () => {
      for (const [file, font] of Object.values(FONTS)) {
        const fontfile = path.join(dir, file);
        if (!existsSync(fontfile)) continue;
        await sharp({ text: { text: '.', font: `${font} 8`, fontfile, rgba: true } }).png().toBuffer();
      }
    })();
    fontRegistrations.set(dir, registration);
    registration.catch(() => fontRegistrations.delete(dir));
  }
  return registration;
}

/**
 * No pack font covers emoji, variation selectors or joiners, so they are omitted instead of drawing missing-glyph boxes.
 * Only the emoji blocks (U+1F000\u2013U+1FAFF) go: CJK Extension B and later sit above them, and Japanese uses some (\ud842\udf9f).
 */
export function prepareTranslation(text: string, lang: string): string {
  const emoji = (c: string) => { const p = c.codePointAt(0)!; return p >= 0x1f000 && p <= 0x1faff; };
  let prepared = [...text].filter((c) => !emoji(c) && c !== '\ufe0f' && c !== '\u200d').join('');
  if (fontFor(lang) !== FONTS.cjk) {
    const punctuation: Record<string, string> = { '「': '“', '」': '”', '『': '‘', '』': '’', '〜': '~', '、': ',', '。': '.' };
    prepared = prepared.replace(/[\uff01-\uff5e]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0xfee0))
      .replace(/\u3000/g, ' ').replace(/[「」『』〜、。]/g, (c) => punctuation[c]);
  }
  return prepared;
}

interface Px { data: Buffer; W: number; H: number }
const lum = (d: Buffer, i: number) => 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];

/** How far apart two colours are (summed over the channels); a bubble's own colour is within LIKE of itself. */
const LIKE = 60;
const dist = (d: Buffer, i: number, c: [number, number, number]) => Math.abs(d[i] - c[0]) + Math.abs(d[i + 1] - c[1]) + Math.abs(d[i + 2] - c[2]);

/** The bubble's colour: the colour at the 80th percentile of brightness in the text's box (text is the minority there). */
export function backgroundOf(px: Px, [x0, y0, x1, y1]: Region['box']): { rgb: [number, number, number]; dark: boolean } {
  const samples: [number, number][] = [];
  for (let y = y0; y < y1; y += 2) for (let x = x0; x < x1; x += 2) { const i = (y * px.W + x) * 3; samples.push([lum(px.data, i), i]); }
  if (!samples.length) return { rgb: [255, 255, 255], dark: false };
  samples.sort((a, b) => a[0] - b[0]);
  const [l, i] = samples[Math.floor(samples.length * 0.8)];
  const mean = samples.reduce((s, v) => s + v[0], 0) / samples.length;
  return { rgb: [px.data[i], px.data[i + 1], px.data[i + 2]], dark: mean < 110 && l < 140 };
}

export interface Mask {
  inside: Uint8Array;
  x0: number; y0: number; w: number; h: number;
  bounds: Region['box'];
  /** The middle of the bubble's area (not of its bounds, which a tail stretches). */
  cx: number; cy: number;
}

/**
 * The bubble's enclosed area: a mask over a search window around the text, or null when the fill leaks out of every
 * window (no closed bubble). The window starts at 1.5 times the text's longer side each way and doubles while the fill
 * reaches its edge: a vertical column of Japanese is a narrow strip of a bubble that can be four columns wide, and a
 * bubble with two lobes is wider still (10-19, a page of ja raws: a window the size of the column read three of seven
 * bubbles as open, and left them untranslated). Capped at 60% of the page.
 */
function bubbleMask(px: Px, box: Region['box'], bg: [number, number, number], texts: Region['box'][], letter: number, lines?: Region['box'][]): Mask | null {
  const bw = box[2] - box[0], bh = box[3] - box[1];
  const cap = Math.max(px.W, px.H) * 0.6;
  for (let g = Math.max(bw, bh) * 1.5; ; g *= 2) {
    const gg = Math.round(Math.min(g, cap));
    const m = maskIn(px, box, bg, Math.max(bw, gg), Math.max(bh, gg), texts, letter, lines);
    if (m !== 'leak') return m;
    // Compare rounded values: a fractional cap rounded down is otherwise unreachable.
    if (gg >= Math.round(cap)) return null;
  }
}

function maskIn(px: Px, box: Region['box'], bg: [number, number, number], gx: number, gy: number, texts: Region['box'][], letter: number, lines?: Region['box'][]): Mask | 'leak' | null {
  const wx0 = Math.max(0, box[0] - gx), wy0 = Math.max(0, box[1] - gy), wx1 = Math.min(px.W, box[2] + gx), wy1 = Math.min(px.H, box[3] + gy);
  const w = wx1 - wx0, h = wy1 - wy0;
  const like = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) like[y * w + x] = dist(px.data, ((wy0 + y) * px.W + (wx0 + x)) * 3, bg) < LIKE ? 1 : 0;
  }
  // 1. Seed the OCR lines, so a stretched group box cannot start a fill in nearby art. Older translations use their
  // region box. Inset the detector's unclip padding, which can cross a tight outline; seed every matching core pixel
  // so a Japanese glyph's closed white counter is not the whole bubble.
  const fill = new Uint8Array(w * h);
  const stack: number[] = [];
  const seed = (b: Region['box'], sx: number, sy: number) => {
    for (let y = Math.max(0, b[1] + sy - wy0); y < Math.min(h, b[3] - sy - wy0); y++) {
      for (let x = Math.max(0, b[0] + sx - wx0); x < Math.min(w, b[2] - sx - wx0); x++) {
        const k = y * w + x;
        if (like[k]) { fill[k] = 1; stack.push(k); }
      }
    }
  };
  const inset = Math.max(0, Math.round(0.3 * letter));
  for (const b of lines ?? [box]) {
    const count = stack.length;
    seed(b, Math.min(inset, Math.floor((b[2] - b[0] - 4) / 2)), Math.min(inset, Math.floor((b[3] - b[1] - 4) / 2)));
    if (stack.length === count) seed(b, 0, 0);
  }
  let edge = 0;
  while (stack.length) {
    const k = stack.pop()!, x = k % w, y = (k / w) | 0;
    if (x === 0 || y === 0 || x === w - 1 || y === h - 1) edge++;
    for (const n of [k - 1, k + 1, k - w, k + w]) {
      if (n < 0 || n >= w * h || fill[n] || !like[n]) continue;
      if ((n === k - 1 && x === 0) || (n === k + 1 && x === w - 1)) continue;
      fill[n] = 1; stack.push(n);
    }
  }
  if (edge > (w + h) * 0.05) return 'leak';
  // 2. everything the fill encloses: what the outside cannot reach without crossing it (the text's strokes)
  const outside = new Uint8Array(w * h);
  for (let x = 0; x < w; x++) for (const y of [0, h - 1]) { const k = y * w + x; if (!fill[k] && !outside[k]) { outside[k] = 1; stack.push(k); } }
  for (let y = 0; y < h; y++) for (const x of [0, w - 1]) { const k = y * w + x; if (!fill[k] && !outside[k]) { outside[k] = 1; stack.push(k); } }
  while (stack.length) {
    const k = stack.pop()!, x = k % w;
    for (const n of [k - 1, k + 1, k - w, k + w]) {
      if (n < 0 || n >= w * h || outside[n] || fill[n]) continue;
      if ((n === k - 1 && x === 0) || (n === k + 1 && x === w - 1)) continue;
      outside[n] = 1; stack.push(n);
    }
  }
  // 3. shrunk by a pixel so the outline stays crisp
  const inside = new Uint8Array(w * h);
  let mx0 = w, my0 = h, mx1 = -1, my1 = -1, sx = 0, sy = 0, n = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const k = y * w + x;
      if (outside[k] || outside[k - 1] || outside[k + 1] || outside[k - w] || outside[k + w]) continue;
      inside[k] = 1;
      sx += x; sy += y; n++;
      if (x < mx0) mx0 = x; if (x > mx1) mx1 = x; if (y < my0) my0 = y; if (y > my1) my1 = y;
    }
  }
  if (mx1 < 0) return null;
  // Letter interiors cannot hold the source: a counter is narrower than the text box around its strokes. Compare
  // dimensions, since OCR padding can cross a tight outline. The area floor is one padded letter square: at four, small
  // bubbles holding a short line ("あれ？", OpenMantra) were refused and their text left untranslated.
  if (n < letter * letter || mx1 - mx0 + 1 < box[2] - box[0] || my1 - my0 + 1 < box[3] - box[1]) return null;
  // A mask covering over a quarter of the page is a panel, so use the caption path.
  if (n > 0.25 * px.W * px.H) return null;
  // 4. A speech bubble holds its text and nothing else, and is not many times the size of it. A panel's light background
  // closed off by the art (a white wall, a sky) passes the fill, and painting it as a bubble wiped the art from a whole
  // panel (10-19). Anything enclosed that is not near a text, or an area over 20 times the texts inside it, is the art.
  const pad = texts.map((t) => { const p = Math.min(t[2] - t[0], t[3] - t[1]) * 0.15; return [t[0] - p, t[1] - p, t[2] + p, t[3] + p]; });
  let stray = 0, textArea = 0;
  for (let y = my0; y <= my1; y++) {
    for (let x = mx0; x <= mx1; x++) {
      const k = y * w + x;
      if (!inside[k] || fill[k]) continue;
      const gx0 = wx0 + x, gy0 = wy0 + y;
      if (!pad.some((t) => gx0 >= t[0] && gx0 < t[2] && gy0 >= t[1] && gy0 < t[3])) stray++;
    }
  }
  for (const t of texts) {
    const tx = (t[0] + t[2]) / 2 - wx0, ty = (t[1] + t[3]) / 2 - wy0;
    if (tx >= 0 && ty >= 0 && tx < w && ty < h && inside[Math.floor(ty) * w + Math.floor(tx)]) textArea += (t[2] - t[0]) * (t[3] - t[1]);
  }
  if (stray > n * 0.02 || n > Math.max(1, textArea) * 20) return null;
  return { inside, x0: wx0, y0: wy0, w, h, bounds: [wx0 + mx0, wy0 + my0, wx0 + mx1 + 1, wy0 + my1 + 1] as Region['box'], cx: wx0 + sx / n, cy: wy0 + sy / n };
}

/** Every pixel of a text room must stay inside the mask; cloud-shaped outlines can bend between sampled corners. */
function insideRect(m: Mask, [x0, y0, x1, y1]: Region['box']): boolean {
  if (x0 < m.x0 || y0 < m.y0 || x1 > m.x0 + m.w || y1 > m.y0 + m.h) return false;
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    if (!m.inside[(y - m.y0) * m.w + x - m.x0]) return false;
  }
  return x1 > x0 && y1 > y0;
}

/** The original aspect-preserving room, with corners kept inside the bubble's outline. */
export function innerRect(m: Mask): Region['box'] {
  const bw = m.bounds[2] - m.bounds[0], bh = m.bounds[3] - m.bounds[1];
  for (let s = 0.9; s > 0.25; s -= 0.05) {
    const box: Region['box'] = [Math.round(m.cx - bw * s / 2), Math.round(m.cy - bh * s / 2),
      Math.round(m.cx + bw * s / 2), Math.round(m.cy + bh * s / 2)];
    if (insideRect(m, box)) return box;
  }
  return centredRect(m, bw / bh);
}

/** Tall Japanese bubbles left English too narrow; also try the largest square and wide rooms about the same middle. */
export function centredRect(m: Mask, aspect: number): Region['box'] {
  const bw = m.bounds[2] - m.bounds[0], bh = m.bounds[3] - m.bounds[1];
  let lo = 1, hi = Math.floor(Math.min(bw, bh * aspect));
  let best: Region['box'] = [Math.round(m.cx), Math.round(m.cy), Math.round(m.cx), Math.round(m.cy)];
  while (lo <= hi) {
    const w = (lo + hi) >> 1, h = Math.max(1, Math.round(w / aspect));
    const x0 = Math.round(m.cx - w / 2), y0 = Math.round(m.cy - h / 2);
    const box: Region['box'] = [x0, y0, x0 + w, y0 + h];
    if (insideRect(m, box)) { best = box; lo = w + 1; } else hi = w - 1;
  }
  return best;
}

/** Grow from the source text, favouring each aspect until the outline blocks that direction. */
export function textRooms(m: Mask, anchor: Region['box'], letter: number): Region['box'][] {
  const start: Region['box'] = [Math.max(m.bounds[0], Math.ceil(anchor[0])), Math.max(m.bounds[1], Math.ceil(anchor[1])),
    Math.min(m.bounds[2], Math.floor(anchor[2])), Math.min(m.bounds[3], Math.floor(anchor[3]))];
  if (start[2] <= start[0] || start[3] <= start[1]) return [];
  // OCR unclip padding can cross a tight outline. Remove at most the detector's padding, as maskIn does.
  const inset = Math.max(0, Math.round(0.3 * letter));
  for (let n = 0; n < inset && !insideRect(m, start); n++) {
    if (start[2] - start[0] > 1) start[0]++;
    if (start[2] - start[0] > 1) start[2]--;
    if (start[3] - start[1] > 1) start[1]++;
    if (start[3] - start[1] > 1) start[3]--;
  }
  // A union crossing a concavity beyond the padding still needs the centroid fallbacks.
  if (!insideRect(m, start)) return [];
  const rooms: Region['box'][] = [];
  for (const aspect of [1, 1.5, (m.bounds[2] - m.bounds[0]) / (m.bounds[3] - m.bounds[1])]) {
    const room: Region['box'] = [...start];
    const blocked = [false, false, false, false];
    const grow = (side: number) => {
      if (blocked[side]) return;
      const strip: Region['box'] = [...room];
      if (side === 0) { strip[2] = room[0]; strip[0]--; }
      else if (side === 1) { strip[3] = room[1]; strip[1]--; }
      else if (side === 2) { strip[0] = room[2]; strip[2]++; }
      else { strip[1] = room[3]; strip[3]++; }
      // Only the new edge needs checking: all previously included pixels are inside already.
      if (!insideRect(m, strip)) { blocked[side] = true; return; }
      room[side] += side < 2 ? -1 : 1;
    };
    while (!blocked.every(Boolean)) {
      const wider = room[2] - room[0] < (room[3] - room[1]) * aspect;
      if ((wider && !(blocked[0] && blocked[2])) || (blocked[1] && blocked[3])) {
        grow(0); grow(2);
      } else {
        grow(1); grow(3);
      }
    }
    rooms.push(room);
  }
  return rooms;
}

/**
 * The largest integer lettering that fits, down to the caller's minimum (nine for standalone callers).
 * Words stay whole whenever they fit at a readable size: letting a break win on size
 * alone hyphenated short words in narrow bubbles ("Do-cto-rs…", Black Jack ni Yoroshiku vol. 1 p. 28), which a letterer
 * never does. Only a word too wide to sit whole at that size (a long name, a run of digits) is broken.
 */
export async function chooseTextFit<T extends { width: number; height: number }>(
  w: number, h: number, letter: number, cjk: boolean,
  measure: (size: number, wrap: 'word' | 'word-char' | 'char') => Promise<T>,
  floor = 9,
) {
  const cap = Math.max(floor, Math.min(Math.round(letter * 0.9), Math.round(h * 0.6)));
  const search = async (mode: 'word' | 'word-char' | 'char', min: number) => {
    let lo = min, hi = cap;
    let best: { measured: T; size: number; wrap: typeof mode; fits: boolean } | undefined;
    while (lo <= hi) {
      const size = Math.floor((lo + hi) / 2);
      const t = await measure(size, mode);
      if (t.height <= h && t.width <= w) {
        best = { measured: t, size, wrap: mode, fits: true }; lo = size + 1;
      } else hi = size - 1;
    }
    return best;
  };
  const fallback = async (mode: 'word-char' | 'char') => ({ measured: await measure(floor, mode), size: floor, wrap: mode, fits: false });
  if (cjk) return await search('char', floor) ?? fallback('char');
  // About the original glyph height: `letter` is the padded line thickness, roughly 2.6 times the glyph.
  const readable = Math.max(floor, 12, Math.round(letter * 0.3));
  const word = await search('word', floor);
  if (word && word.size >= readable) return word;
  return await search('word-char', readable) ?? word ?? fallback('word-char');
}

/** A webtoon uses its width, so its length cannot make the lettering floor enormous. */
export function sizeFloor(pageW: number, pageH: number): number {
  return Math.max(12, Math.round(0.0075 * Math.min(pageW, pageH) * 2));
}

export async function fitText(text: string, dark: boolean, font: string, w: number, h: number, letter: number, cjk: boolean, floor: number, wrapAtFloor?: 'word' | 'word-char' | 'char') {
  const markup = `<span foreground="${dark ? 'white' : 'black'}">${esc(text)}</span>`;
  // Pango's word wrap can draw a line a pixel wider than the width it was given (353 px for 352 at some sizes, Black Jack
  // ni Yoroshiku vol. 1 p. 31). Such a size counted as not fitting, and since fitting is then not monotonic, the search
  // settled on a far smaller size. Laying out a little narrower than the room keeps that overhang inside it.
  const layout = Math.max(1, Math.floor(w * 0.96));
  const measure = async (size: number, wrap: 'word' | 'word-char' | 'char') => {
    const t = await sharp({ text: { text: markup, font: `${font} ${size}`, width: layout, dpi: 72,
      align: 'centre', wrap, rgba: true } }).png().toBuffer({ resolveWithObject: true });
    return { ...t, width: t.info.width, height: t.info.height };
  };
  // Box growth asks whether whole words fit at the floor; other paths keep their original size search.
  const measured = wrapAtFloor ? await measure(floor, wrapAtFloor) : undefined;
  const choice = measured ? { measured, size: floor, wrap: wrapAtFloor!, fits: measured.width <= w && measured.height <= h }
    : await chooseTextFit(w, h, letter, cjk, measure, floor);
  const t = choice.measured;
  // A non-fitting bitmap stays at the floor: renderPage gives it a box rather than shrinking its glyphs.
  return { ...t, size: choice.size, fits: choice.fits, wrap: choice.wrap };
}

/** Shared mask pixels over the smaller mask's pixel count, in page coordinates. */
const overlap = (a: Mask, b: Mask) => {
  const x0 = Math.max(a.bounds[0], b.bounds[0]), y0 = Math.max(a.bounds[1], b.bounds[1]);
  const x1 = Math.min(a.bounds[2], b.bounds[2]), y1 = Math.min(a.bounds[3], b.bounds[3]);
  if (x1 <= x0 || y1 <= y0) return 0;
  let shared = 0;
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    if (a.inside[(y - a.y0) * a.w + x - a.x0] && b.inside[(y - b.y0) * b.w + x - b.x0]) shared++;
  }
  return shared / Math.min(a.inside.reduce((n, p) => n + p, 0), b.inside.reduce((n, p) => n + p, 0));
};
const intersects = (a: Region['box'], b: Region['box']) =>
  a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];
const middle = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];

/** For renderVision.ts, which draws helper pages partly through here; today's pages pass none. */
export interface RenderOptions {
  /** Regions known to be on the art (helper captions): drawn in the caption box, with no flood fill and no sound-effect skip. */
  onArt?: ReadonlySet<Region>;
  /** The format to answer in, when `bytes` is an already prepared copy of a page stored in another format. */
  format?: 'png' | 'jpeg' | 'webp';
}

/**
 * The translated copy of a page: `bytes` is the page as stored, `regions` the bubbles (in the page's pixels) with their
 * translations, in reading order. Returns bytes in the page's own format. Appends one report entry per nonempty group
 * when requested, including groups left as drawn as sound effects or because no room holds text.
 */
/**
 * A box in whole pixels inside the page: start floored, end ceiled, so a box never shrinks into its lettering. sharp
 * takes only integers, and the page-vision helper's boxes are decimals (OCR's always were whole).
 */
export function normalizeBox([x0, y0, x1, y1]: Region['box'], W: number, H: number): Region['box'] {
  const clamp = (v: number, max: number) => Math.min(max, Math.max(0, v));
  return [clamp(Math.floor(x0), W), clamp(Math.floor(y0), H), clamp(Math.ceil(x1), W), clamp(Math.ceil(y1), H)];
}

export async function renderPage(bytes: Buffer, input: Region[], lang: string, fontDir: string, report?: GroupReport[], opts: RenderOptions = {}): Promise<{ buffer: Buffer; contentType: string }> {
  await registerFonts(fontDir);
  const meta = await sharp(bytes).metadata();
  const W = meta.width ?? 0, H = meta.height ?? 0;
  // Every box in whole pixels, once, so every later step and every caller gets it. opts.onArt holds the caller's
  // objects, so it is asked through `original`.
  const original = new Map<Region, Region>();
  const regions = input.map((r) => {
    const n = { ...r, box: normalizeBox(r.box, W, H), lines: r.lines?.map((l) => normalizeBox(l, W, H)) };
    original.set(n, r);
    return n;
  });
  const floor = sizeFloor(W, H);
  const data = await sharp(bytes).removeAlpha().toColourspace('srgb').raw().toBuffer();
  const px: Px = { data, W, H };
  const [, font] = fontFor(lang);
  const cjk = fontFor(lang) === FONTS.cjk;

  // Each translated text, its colour, and its bubble when it is in one.
  type Spot = { r: Region; text: string; box: Region['box']; bg: ReturnType<typeof backgroundOf>; mask: Mask | null };
  const spots: Spot[] = [];
  for (const r of regions) {
    const text = prepareTranslation(r.text, lang).trim();
    if (!text) continue;
    const box = [Math.max(0, r.box[0]), Math.max(0, r.box[1]), Math.min(W, r.box[2]), Math.min(H, r.box[3])] as Region['box'];
    if (box[2] - box[0] < 6 || box[3] - box[1] < 6) continue;
    const bg = backgroundOf(px, box);
    const onArt = opts.onArt?.has(original.get(r) ?? r);
    spots.push({ r, text, box, bg, mask: onArt ? null : bubbleMask(px, box, bg.rgb, regions.map((x) => x.box), r.letter, r.lines) });
  }
  // Texts in one bubble are drawn as one, in reading order.
  const groups: Spot[][] = [];
  for (const s of spots) {
    const same = s.mask && groups.find((g) => g[0].mask && overlap(g[0].mask, s.mask!) > 0.5);
    if (same) same.push(s); else groups.push([s]);
  }

  // Include even untranslated/skipped source boxes. Masks are known before anything is drawn.
  const neighbours = groups.map((g) => {
    const members = new Set(g.map((s) => s.r));
    return [...regions.filter((r) => !members.has(r)).map((r) => r.box),
      ...groups.filter((other) => other !== g).flatMap((other) => other[0].mask ? [other[0].mask.bounds] : [])];
  });
  const drawn: Region['box'][] = [];
  const comps: sharp.OverlayOptions[] = [];
  for (const [groupIndex, g] of groups.entries()) {
    const first = g[0];
    const text = g.map((s) => s.text).join(cjk ? '' : ' ');
    const letter = middle(g.map((s) => s.r.letter));
    const entry: GroupReport | undefined = report ? {
      n: g.length, boxes: g.map((s) => s.box), source: g.map((s) => s.r.source).join('|'), text, letter, dark: first.bg.dark,
      outcome: 'no-room',
      mask: first.mask ? {
        bounds: first.mask.bounds,
        centroidInside: !!first.mask.inside[(Math.round(first.mask.cy) - first.mask.y0) * first.mask.w
          + Math.round(first.mask.cx) - first.mask.x0],
      } : null,
      paint: null, room: null, size: null, glyphPx: null, textRect: null, wrap: null,
    } : undefined;
    if (entry) report!.push(entry);
    const anchor: Region['box'] = [Math.min(...g.map((s) => s.box[0])), Math.min(...g.map((s) => s.box[1])),
      Math.max(...g.map((s) => s.box[2])), Math.max(...g.map((s) => s.box[3]))];
    const pad = Math.round(Math.min(anchor[2] - anchor[0], anchor[3] - anchor[1]) * 0.12) + 4;
    const caption: Region['box'] = [Math.max(0, anchor[0] - pad), Math.max(0, anchor[1] - pad),
      Math.min(W, anchor[2] + pad), Math.min(H, anchor[3] + pad)];
    let areas: Region['box'][];
    if (first.mask) {
      const { mask } = first;
      areas = [...textRooms(mask, anchor, letter), innerRect(mask), centredRect(mask, 1), centredRect(mask, 1.5)];
    } else {
      // Not in a closed bubble: a caption or a sound effect drawn on the art. A few characters (咚咚, ドン) are a sound
      // effect, left as drawn; anything longer is a caption, set in a rounded box.
      const { r } = first;
      if (!r.keep && !opts.onArt?.has(original.get(r) ?? r) && [...r.source.replace(/[\s.…!?！？。、~～-]/g, '')].length <= 3) {
        if (entry) entry.outcome = 'sfx-skip';
        continue;
      }
      areas = [caption];
    }
    const measureArea = async (area: Region['box'], wrapAtFloor?: 'word' | 'word-char' | 'char') => {
      const aw = area[2] - area[0], ah = area[3] - area[1];
      const inner = Math.max(2, Math.round(Math.min(aw, ah) * 0.06));
      const w = Math.max(1, aw - 2 * inner), h = Math.max(1, ah - 2 * inner);
      if (!wrapAtFloor && (w < 8 || h < 8)) return undefined;
      const t = await fitText(text, first.bg.dark, font, w, h, letter, cjk, floor, wrapAtFloor);
      return { area, t, w, h };
    };
    let chosen: Awaited<ReturnType<typeof measureArea>>;
    for (const area of areas) {
      const candidate = await measureArea(area);
      if (!candidate) continue;
      const { t, w, h } = candidate;
      const better = !chosen || (t.fits && !chosen.t.fits) || (t.fits === chosen.t.fits && (t.fits
        ? t.size > chosen.t.size || (t.size === chosen.t.size && w * h > chosen.w * chosen.h)
        : w > chosen.w || (w === chosen.w && w * h > chosen.w * chosen.h)));
      if (better) chosen = candidate;
    }
    const boxed = !chosen?.t.fits;
    if (boxed) {
      const obstacles = [...neighbours[groupIndex], ...drawn];
      const cap = Math.floor(W * H * 0.25);
      const areaOf = (b: Region['box']) => (b[2] - b[0]) * (b[3] - b[1]);
      const room: Region['box'] = [...caption];
      // Discard only padding that meets a neighbour, retaining the source union even if it overlaps already.
      const padding: Region['box'][] = [[caption[0], caption[1], anchor[0], caption[3]],
        [caption[0], caption[1], caption[2], anchor[1]], [anchor[2], caption[1], caption[2], caption[3]],
        [caption[0], anchor[3], caption[2], caption[3]]];
      for (let side = 0; side < 4; side++) {
        if (obstacles.some((n) => intersects(padding[side], n))) room[side] = anchor[side];
      }
      if (areaOf(room) > cap) {
        // The source must be covered, including a source union already larger than the growth cap.
        for (let side = 0; side < 4; side++) room[side] = anchor[side];
      }
      const blocked = [false, false, false, false];
      chosen = undefined;
      // Keep the original 0, 1, 2, 4, ... growth rounds, refining each side before stopping it.
      for (let growth = 0; ; growth = Math.max(1, growth * 2)) {
        const candidate = await measureArea([...room], cjk ? 'char' : 'word');
        if (candidate) chosen = candidate;
        if (candidate?.t.fits || blocked.every(Boolean)) break;
        const step = Math.max(1, growth);
        for (let side = 0; side < 4; side++) {
          if (blocked[side]) continue;
          for (let sideStep = step; ; sideStep = Math.max(1, Math.floor(sideStep / 2))) {
            const next: Region['box'] = [...room];
            next[side] += side < 2 ? -sideStep : sideStep;
            if (next[0] < 0 || next[1] < 0 || next[2] > W || next[3] > H || areaOf(next) > cap
              || obstacles.some((n) => intersects(next, n))) {
              if (sideStep > 1) continue;
              blocked[side] = true;
            } else room[side] = next[side];
            break;
          }
        }
      }
      if (!chosen?.t.fits) chosen = await measureArea([...room], cjk ? 'char' : 'word-char');
      else {
        // Growth only asks whether whole words fit at the floor. In the box it settled on, set the text as large as it
        // fits, never under the floor and never changing the box (its neighbours were checked for this box).
        const refit = await measureArea(chosen.area);
        if (refit?.t.fits && refit.t.size >= floor) chosen = refit;
      }
    }
    if (!chosen) continue;
    const { area, t } = chosen;
    // A boxed fallback paints only its box, never the bubble mask.
    const { mask, bg } = first;
    if (mask && !boxed) {
      const ov = Buffer.alloc(mask.w * mask.h * 4);
      for (let k = 0; k < mask.w * mask.h; k++) {
        if (!mask.inside[k]) continue;
        ov[k * 4] = bg.rgb[0]; ov[k * 4 + 1] = bg.rgb[1]; ov[k * 4 + 2] = bg.rgb[2]; ov[k * 4 + 3] = 255;
      }
      comps.push({ input: ov, raw: { width: mask.w, height: mask.h, channels: 4 }, left: mask.x0, top: mask.y0 });
      if (entry) entry.paint = mask.bounds;
      drawn.push(mask.bounds);
    } else {
      const aw = area[2] - area[0], ah = area[3] - area[1], rad = Math.round(Math.min(aw, ah) * 0.18);
      comps.push({ input: Buffer.from(`<svg width="${aw}" height="${ah}"><rect width="${aw}" height="${ah}" rx="${rad}" ry="${rad}" fill="rgb(${bg.rgb.join(',')})"/></svg>`), left: area[0], top: area[1] });
      if (entry) entry.paint = area;
      drawn.push(area);
    }
    const left = area[0] + Math.round((area[2] - area[0] - t.info.width) / 2);
    const top = area[1] + Math.round((area[3] - area[1] - t.info.height) / 2);
    if (entry) {
      entry.outcome = boxed ? 'boxed' : 'fit';
      entry.room = [chosen.w, chosen.h];
      entry.size = t.size;
      entry.glyphPx = t.size;
      entry.textRect = [left, top, left + t.info.width, top + t.info.height];
      entry.wrap = t.wrap;
    }
    drawn.push([left, top, left + t.info.width, top + t.info.height]);
    // Overflow at the stopping point may cross the page edge. Crop the bitmap to the page without rescaling any glyphs.
    const x0 = Math.max(0, left), y0 = Math.max(0, top);
    const x1 = Math.min(W, left + t.info.width), y1 = Math.min(H, top + t.info.height);
    if (x1 > x0 && y1 > y0) {
      const input = x0 === left && y0 === top && x1 - x0 === t.info.width && y1 - y0 === t.info.height ? t.data
        : await sharp(t.data).extract({ left: x0 - left, top: y0 - top, width: x1 - x0, height: y1 - y0 }).png().toBuffer();
      comps.push({ input, left: x0, top: y0 });
    }
  }
  const img = sharp(bytes).composite(comps);
  const fmt = opts.format ?? (meta.format === 'png' ? 'png' : meta.format === 'webp' ? 'webp' : 'jpeg');
  const buffer = await (fmt === 'png' ? img.png() : fmt === 'webp' ? img.webp({ quality: 88 }) : img.jpeg({ quality: 88, mozjpeg: true })).toBuffer();
  return { buffer, contentType: `image/${fmt}` };
}
