import path from 'node:path';
import { existsSync, readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { createCanvas, GlobalFonts, type Canvas, type SKRSContext2D } from '@napi-rs/canvas';
import { FONTS } from './render';

export type Area = { kind: 'rect'; box: [number, number, number, number] }
  | { kind: 'mask'; x0: number; y0: number; w: number; h: number; inside: Uint8Array };
export interface LayoutOpts {
  font: string; start: number; floor: number; max: number; cjk: boolean;
  outline: number | ((size: number) => number); tilt?: number; shrinkToFloor?: boolean; measurements?: Measurements;
  /** Mask areas only: when the centred block overflows, try other block centres inside the same mask (fix-b1d). */
  offCentre?: boolean;
}
export interface Laid {
  size: number; lines: string[]; lineHeight: number; width: number; height: number;
  fits: boolean; hyphenated: boolean; rect: [number, number, number, number];
}
export interface Style { fill: [number, number, number]; outline: [number, number, number] | null; outlineWidth: number }

export const PIXEL_BUDGET = 64 * 1024 * 1024;
const pool: Canvas[] = [];
export class CanvasTooLarge extends Error {
  constructor() { super('Canvas exceeds the 64 MiB pixel budget'); this.name = 'CanvasTooLarge'; }
}

/** Borrowed until the next call: finish drawing/exporting before asking for another canvas. */
export function canvasFor(w: number, h: number): Canvas {
  if (!Number.isSafeInteger(w) || !Number.isSafeInteger(h) || w <= 0 || h <= 0) throw new RangeError('Invalid canvas dimensions');
  if (w * h * 4 > PIXEL_BUDGET) throw new CanvasTooLarge();
  let canvas = pool.find((c) => c.width === w && c.height === h);
  if (!canvas) {
    const used = pool.reduce((n, c) => n + c.width * c.height * 4, 0);
    if (pool.length < 2 && used + w * h * 4 <= PIXEL_BUDGET) canvas = createCanvas(w, h);
    else {
      canvas = pool[0];
      // Zero-sized idle slots retain the object, without pixels, even for a full-budget request.
      for (const other of pool) if (other !== canvas && other.width * other.height * 4 + w * h * 4 > PIXEL_BUDGET) {
        other.width = 0; other.height = 0;
      }
      // Shrink first: no intermediate old-height/new-width surface can exceed the budget.
      canvas.width = 0; canvas.height = h; canvas.width = w;
    }
  }
  const at = pool.indexOf(canvas);
  if (at >= 0) pool.splice(at, 1);
  pool.push(canvas);
  // reset clears pixels, transforms, clips, saved state and paint settings, unlike clearRect.
  canvas.getContext('2d').reset();
  return canvas;
}

// Measuring and coverage share one small surface, never a page/region-sized allocation.
const measuring = createCanvas(256, 192);
const measureCtx = measuring.getContext('2d');
const directories = new Set<string>();
const coverage = new Map<string, Map<string, boolean>>();
const missingInk = new Map<string, string>();
const fontCoverage = new Map<string, (code: number) => boolean>();
const available = new Map<string, boolean>();

/** Read the pack's Unicode cmap so native installed-font fallback cannot masquerade as coverage. */
function fontInfo(data: Buffer): { family: string; has: (code: number) => boolean } {
  const tables = new Map<string, number>();
  for (let i = 0; i < data.readUInt16BE(4); i++) {
    const at = 12 + i * 16;
    tables.set(data.toString('ascii', at, at + 4), data.readUInt32BE(at + 8));
  }
  const name = tables.get('name')!, cmap = tables.get('cmap')!;
  let family = '', rank = -1;
  for (let i = 0; i < data.readUInt16BE(name + 2); i++) {
    const at = name + 6 + i * 12, platform = data.readUInt16BE(at), id = data.readUInt16BE(at + 6);
    if (id !== 1 && id !== 16) continue;
    const unicode = platform === 0 || platform === 3;
    const score = (id === 16 ? 10 : 0) + (unicode ? 2 : 0) + (data.readUInt16BE(at + 4) === 0x409 ? 1 : 0);
    if (score <= rank) continue;
    const start = name + data.readUInt16BE(name + 4) + data.readUInt16BE(at + 10);
    const bytes = Buffer.from(data.subarray(start, start + data.readUInt16BE(at + 8)));
    family = unicode ? bytes.swap16().toString('utf16le') : bytes.toString('latin1'); rank = score;
  }
  if (!family) throw new Error('Font has no family name');
  const maps: ((code: number) => boolean)[] = [];
  for (let i = 0; i < data.readUInt16BE(cmap + 2); i++) {
    const record = cmap + 4 + i * 8, platform = data.readUInt16BE(record), encoding = data.readUInt16BE(record + 2);
    if (platform !== 0 && !(platform === 3 && (encoding === 1 || encoding === 10))) continue;
    const table = cmap + data.readUInt32BE(record + 4), format = data.readUInt16BE(table);
    if (format === 12) {
      const count = data.readUInt32BE(table + 12);
      maps.push((code) => {
        let low = 0, high = count - 1;
        while (low <= high) {
          const mid = (low + high) >>> 1, at = table + 16 + mid * 12;
          const start = data.readUInt32BE(at), end = data.readUInt32BE(at + 4);
          if (code < start) high = mid - 1;
          else if (code > end) low = mid + 1;
          else return data.readUInt32BE(at + 8) + code - start !== 0;
        }
        return false;
      });
    } else if (format === 4) {
      const count = data.readUInt16BE(table + 6) / 2, ends = table + 14, starts = ends + count * 2 + 2;
      const deltas = starts + count * 2, offsets = deltas + count * 2;
      maps.push((code) => {
        if (code > 0xffff) return false;
        for (let i = 0; i < count; i++) {
          if (code > data.readUInt16BE(ends + i * 2)) continue;
          if (code < data.readUInt16BE(starts + i * 2)) return false;
          const delta = data.readInt16BE(deltas + i * 2), offset = data.readUInt16BE(offsets + i * 2);
          if (!offset) return ((code + delta) & 0xffff) !== 0;
          const glyph = data.readUInt16BE(offsets + i * 2 + offset + (code - data.readUInt16BE(starts + i * 2)) * 2);
          return glyph !== 0 && ((glyph + delta) & 0xffff) !== 0;
        }
        return false;
      });
    }
  }
  if (!maps.length) throw new Error(`Font ${family} has no supported Unicode cmap`);
  return { family, has: (code) => maps.some((has) => has(code)) };
}

/** Share declared-family coverage with runs(); an explicit alias is reserved for bundled faces. */
export function registerCanvasFont(filename: string, alias?: string): string {
  const info = fontInfo(readFileSync(filename));
  if (!GlobalFonts.registerFromPath(filename, alias)) throw new Error('Could not register font');
  const family = alias ?? info.family;
  fontCoverage.set(family, info.has);
  coverage.clear(); missingInk.clear(); available.clear();
  return family;
}

export function registerCanvasFonts(fontDir: string): void {
  const dir = path.resolve(fontDir);
  if (directories.has(dir)) return;
  // Keep the display fixture available; render.ts's OCR font list stays unchanged.
  for (const file of new Set([...Object.values(FONTS).map(([file]) => file), 'Bangers-Regular.ttf'])) {
    const filename = path.join(dir, file);
    if (!existsSync(filename)) continue;
    registerCanvasFont(filename);
  }
  directories.add(dir);
  coverage.clear(); missingInk.clear(); available.clear();
}

const cssFamily = (family: string) => JSON.stringify(family);
function families(font: string): string[] {
  return (font.match(/"[^"]*"|'[^']*'|[^,]+/g) ?? []).map((s) => s.trim().replace(/^['"]|['"]$/g, '')).filter(Boolean);
}
function signature(char: string, family: string): string {
  measureCtx.reset(); measureCtx.font = `96px ${cssFamily(family)}`;
  const m = measureCtx.measureText(char);
  measureCtx.fillText(char, 24, 130);
  const hash = createHash('sha256').update(measureCtx.getImageData(0, 0, 256, 192).data).digest('hex');
  return `${m.width}:${m.actualBoundingBoxLeft}:${m.actualBoundingBoxRight}:${hash}`;
}
function covers(char: string, family: string): boolean {
  let cache = coverage.get(family);
  if (!cache) { cache = new Map(); coverage.set(family, cache); }
  const cached = cache.get(char);
  if (cached !== undefined) return cached;
  let registered = available.get(family);
  if (registered === undefined) { registered = GlobalFonts.has(family); available.set(family, registered); }
  let result = false;
  if (registered) {
    if (/^\s$/u.test(char)) result = true;
    else if (fontCoverage.get(family)?.(char.codePointAt(0)!) !== false) {
      let missing = missingInk.get(family);
      if (!missing) { missing = signature('\u{10ffff}', family); missingInk.set(family, missing); }
      result = signature(char, family) !== missing;
    }
  }
  if (cache.size >= 4096) cache.clear();
  cache.set(char, result);
  return result;
}

/** True when `fallback` draws some character of `text` that `family` lacks, by each face's cmap and real ink. */
/** Whether `family` is registered with the canvas. */
export function hasFamily(family: string): boolean {
  return GlobalFonts.has(family);
}
/** Keep contiguous characters in a face together, preserving kerning and script shaping. */
export function runs(text: string, families: string[]): { text: string; family: string }[] {
  const result: { text: string; family: string }[] = [];
  for (const char of text) {
    // An uncovered character goes to the final fallback; its native .notdef/system fallback is explicit.
    const family = families.find((f) => covers(char, f)) ?? families.at(-1) ?? 'sans-serif';
    const last = result.at(-1);
    if (last?.family === family) last.text += char;
    else result.push({ text: char, family });
  }
  return result;
}

interface Metrics { left: number; right: number; ascent: number; descent: number; width: number; advance: number }
/** Owned by one render, shared by its layouts and final drawing; never retained between pages. */
export type Measurements = Map<string, Metrics>;
function metrics(text: string, size: number, faces: string[], cache?: Measurements): Metrics {
  const key = JSON.stringify([faces, size, text]);
  const cached = cache?.get(key);
  if (cached) return cached;
  let advance = 0, left = Infinity, right = -Infinity, ascent = 0, descent = 0;
  for (const run of runs(text, faces)) {
    measureCtx.font = `${size}px ${cssFamily(run.family)}`;
    const m = measureCtx.measureText(run.text);
    left = Math.min(left, advance - m.actualBoundingBoxLeft);
    right = Math.max(right, advance + m.actualBoundingBoxRight);
    ascent = Math.max(ascent, m.actualBoundingBoxAscent); descent = Math.max(descent, m.actualBoundingBoxDescent);
    advance += m.width;
  }
  if (!Number.isFinite(left)) left = right = 0;
  const result = { left, right, ascent, descent, width: right - left, advance };
  cache?.set(key, result);
  return result;
}

interface Token { text: string; breakAfter?: boolean }
/** Sum word advances while retaining the first/last ink bearings and each word's vertical ink. */
function joined(ms: Metrics[], space: number): Metrics {
  let advance = 0, left = Infinity, right = -Infinity, ascent = 0, descent = 0;
  for (const m of ms) {
    left = Math.min(left, advance + m.left); right = Math.max(right, advance + m.right);
    ascent = Math.max(ascent, m.ascent); descent = Math.max(descent, m.descent);
    advance += m.advance + space;
  }
  if (!ms.length) return { left: 0, right: 0, ascent: 0, descent: 0, advance: 0, width: 0 };
  return { left, right, ascent, descent, advance: advance - space, width: right - left };
}

/** Exact minimax partition, then maximise its shortest line. Build widths and the minimax table once per size. */
function balanced(tokens: Token[], counts: number, separator: string, ms: Metrics[], space: number): (count: number) => string[] | null {
  const n = tokens.length;
  const widths: number[][] = Array.from({ length: n }, () => []);
  for (let a = 0; a < n; a++) {
    let advance = 0, left = Infinity, right = -Infinity;
    for (let b = a; b < n; b++) {
      if (b > a && tokens[b - 1].breakAfter) break;
      left = Math.min(left, advance + ms[b].left); right = Math.max(right, advance + ms[b].right);
      widths[a][b + 1] = right - left;
      advance += ms[b].advance + space;
    }
  }
  const longest = Array.from({ length: counts + 1 }, () => Array(n + 1).fill(Infinity) as number[]);
  longest[0][0] = 0;
  for (let k = 1; k <= counts; k++) for (let end = k; end <= n; end++) for (let begin = k - 1; begin < end; begin++) {
    const width = widths[begin][end];
    if (width !== undefined) longest[k][end] = Math.min(longest[k][end], Math.max(longest[k - 1][begin], width));
  }
  return (count) => {
    const bound = longest[count][n];
    if (!Number.isFinite(bound)) return null;
    const shortest = Array.from({ length: count + 1 }, () => Array(n + 1).fill(-Infinity) as number[]);
    const previous = Array.from({ length: count + 1 }, () => Array(n + 1).fill(-1) as number[]);
    shortest[0][0] = Infinity;
    for (let k = 1; k <= count; k++) for (let end = k; end <= n; end++) for (let begin = k - 1; begin < end; begin++) {
      const width = widths[begin][end];
      if (width === undefined || width > bound + 1e-6) continue;
      const value = Math.min(shortest[k - 1][begin], width);
      if (value > shortest[k][end]) { shortest[k][end] = value; previous[k][end] = begin; }
    }
    const lines: string[] = [];
    for (let k = count, end = n; k > 0; k--) {
      const begin = previous[k][end];
      if (begin < 0) return null;
      lines.unshift(tokens.slice(begin, end).map((t) => t.text).join(separator)); end = begin;
    }
    return lines;
  };
}

interface Room { box: Laid['rect']; cx: number; cy: number; outside: (box: Laid['rect']) => number }
function roomFor(area: Area): Room {
  if (area.kind === 'rect') {
    const [x0, y0, x1, y1] = area.box;
    return { box: area.box, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, outside: ([l, t, r, b]) => {
      const total = Math.max(0, r - l) * Math.max(0, b - t);
      return total - Math.max(0, Math.min(r, x1) - Math.max(l, x0)) * Math.max(0, Math.min(b, y1) - Math.max(t, y0));
    } };
  }
  const { x0, y0, w, h, inside } = area;
  let sx = 0, sy = 0, count = 0;
  // Per-row prefix counts detect holes as well as either edge of a row's inside span.
  const rows = new Uint32Array((w + 1) * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const present = inside[y * w + x] ? 1 : 0;
    rows[y * (w + 1) + x + 1] = rows[y * (w + 1) + x] + present;
    if (present) { sx += x + 0.5; sy += y + 0.5; count++; }
  }
  return { box: [x0, y0, x0 + w, y0 + h], cx: x0 + (count ? sx / count : w / 2), cy: y0 + (count ? sy / count : h / 2),
    outside: ([l, t, r, b]) => {
      l = Math.floor(l - x0); r = Math.ceil(r - x0); t = Math.floor(t - y0); b = Math.ceil(b - y0);
      let covered = 0;
      const left = Math.max(0, Math.min(w, l)), right = Math.max(0, Math.min(w, r));
      for (let y = Math.max(0, t); y < Math.min(h, b); y++) covered += rows[y * (w + 1) + right] - rows[y * (w + 1) + left];
      return Math.max(0, r - l) * Math.max(0, b - t) - covered;
    } };
}

interface Candidate { laid: Laid; overflow: number; cost: number }
/** Axis-aligned claim of a rotated ink block, including its outline and antialias padding. */
export function rotatedBounds(box: Laid['rect'], tilt: number, centre = box): Laid['rect'] {
  if (!tilt) return [...box];
  const angle = tilt * Math.PI / 180, cos = Math.cos(angle), sin = Math.sin(angle);
  const cx = (centre[0] + centre[2]) / 2, cy = (centre[1] + centre[3]) / 2;
  const points = [ [box[0], box[1]], [box[2], box[1]], [box[0], box[3]], [box[2], box[3]] ]
    .map(([x, y]) => [cx + (x - cx) * cos - (y - cy) * sin, cy + (x - cx) * sin + (y - cy) * cos]);
  return [Math.min(...points.map((p) => p[0])), Math.min(...points.map((p) => p[1])),
    Math.max(...points.map((p) => p[0])), Math.max(...points.map((p) => p[1]))];
}

/**
 * The block centre nearest (cx, cy) on a bounded grid inside `box` where `fits` holds, or null. A tailed or lopsided
 * bubble's widest band is often off its centroid (fix-b1d). At most 17 rows by 9 columns of centres are tried.
 */
function offCentre(cx: number, cy: number, width: number, height: number, box: Laid['rect'],
  fits: (x: number, y: number) => boolean): [number, number] | null {
  const [x0, y0, x1, y1] = box;
  if (width > x1 - x0 || height > y1 - y0) return null;
  const axis = (lo: number, hi: number, at: number, steps: number) => {
    const step = Math.max(2, (hi - lo) / steps), out = [at];
    for (let d = step; at - d >= lo - 1e-6 || at + d <= hi + 1e-6; d += step) {
      if (at - d >= lo - 1e-6) out.push(at - d);
      if (at + d <= hi + 1e-6) out.push(at + d);
    }
    return out;
  };
  const xs = axis(x0 + width / 2, x1 - width / 2, cx, 8), ys = axis(y0 + height / 2, y1 - height / 2, cy, 16);
  const centres = xs.flatMap((x) => ys.map((y) => [x, y] as [number, number]))
    .sort((a, b) => (a[0] - cx) ** 2 + (a[1] - cy) ** 2 - (b[0] - cx) ** 2 - (b[1] - cy) ** 2);
  for (const [x, y] of centres) if ((x !== cx || y !== cy) && fits(x, y)) return [x, y];
  return null;
}

export function layout(text: string, area: Area, o: LayoutOpts): Laid {
  const faces = families(o.font), room = roomFor(area), measurements = o.measurements ?? new Map();
  const clean = text.trim().replace(/\s+/gu, ' ');
  const floor = Math.max(o.floor, o.shrinkToFloor ? 0 : Math.ceil(o.start / 2));
  const tokens: Token[] = (o.cjk ? [...clean] : clean.split(' ')).filter(Boolean).map((text) => ({ text }));
  if (!tokens.length) return { size: Math.max(floor, o.max), lines: [], lineHeight: 0, width: 0, height: 0,
    fits: true, hyphenated: false, rect: [room.cx, room.cy, room.cx, room.cy] };
  const separator = o.cjk ? '' : ' ';
  // Off-centre centres are searched only once the centred search has found nothing at any size (fix-b1d): bubbles that
  // fit centred keep their layout.
  let moving = false;
  const attempt = (parts: Token[], hyphenated: boolean, minimum: number): Candidate | undefined => {
    let fallback: Candidate | undefined;
    const maximum = Math.max(floor, o.max);
    const atSize = (size: number): Candidate | undefined => {
      const outline = typeof o.outline === 'function' ? o.outline(size) : o.outline * size / o.start, padding = outline + 1;
      const wordMetrics = parts.map((part) => metrics(part.text, size, faces, measurements));
      const space = separator ? metrics(separator, size, faces, measurements).advance : 0;
      const measured = (s: string) => joined((o.cjk ? [...s] : s.split(' ')).map((word) => metrics(word, size, faces, measurements)), space);
      const full = joined(wordMetrics, space);
      const lineHeight = Math.ceil(Math.max(size * 1.2, full.ascent + full.descent + 2 * padding));
      const counts = Math.min(parts.length, Math.max(1, 1 + Math.floor((room.box[3] - room.box[1]) / lineHeight)));
      const partition = balanced(parts, counts, separator, wordMetrics, space);
      let winner: Candidate | undefined;
      for (let count = 1; count <= counts; count++) {
        const lines = partition(count);
        if (!lines) continue;
        const ms = lines.map(measured), widths = ms.map((m) => m.width + 2 * padding);
        const cellHeight = Math.max(...ms.map((m) => m.ascent + m.descent)) + 2 * padding;
        const width = Math.max(...widths), height = cellHeight + (count - 1) * lineHeight;
        const [x0, y0, x1, y1] = room.box;
        // When larger than the bounds, keep a centred overflowing block, rather than anchoring a corner.
        const cx = width <= x1 - x0 ? Math.max(x0 + width / 2, Math.min(x1 - width / 2, room.cx)) : (x0 + x1) / 2;
        const cy = height <= y1 - y0 ? Math.max(y0 + height / 2, Math.min(y1 - height / 2, room.cy)) : (y0 + y1) / 2;
        // Every line's own rect (with outline and antialias padding) must lie inside the room; `stop` ends the sum early.
        const overflowAt = (cx: number, top: number, stop = Infinity) => {
          let sum = 0;
          for (let i = 0; i < count && sum <= stop; i++) {
            const hh = (ms[i].ascent + ms[i].descent) / 2 + padding;
            const yc = top + cellHeight / 2 + i * lineHeight;
            sum += room.outside(rotatedBounds([cx - widths[i] / 2, yc - hh, cx + widths[i] / 2, yc + hh], o.tilt ?? 0,
              [cx - width / 2, top, cx + width / 2, top + height]));
          }
          return sum;
        };
        const centred = cy - height / 2, overflow = overflowAt(cx, centred);
        let top = centred, at = cx;
        if (overflow > 1e-6 && moving && area.kind === 'mask') {
          const moved = offCentre(cx, cy, width, height, room.box, (x, y) => overflowAt(x, y - height / 2, 1e-6) <= 1e-6);
          if (moved) { at = moved[0]; top = moved[1] - height / 2; }
        }
        const cost = width + 0.5 * (width - Math.min(...widths));
        const candidate: Candidate = { overflow: top === centred && at === cx ? overflow : 0, cost, laid: { size, lines, lineHeight, width, height,
          fits: overflow <= 1e-6 || top !== centred || at !== cx, hyphenated, rect: [at - width / 2, top, at + width / 2, top + height] } };
        if (candidate.laid.fits && (!winner || cost < winner.cost)) winner = candidate;
        if (size === floor && (!fallback || overflow < fallback.overflow || (overflow === fallback.overflow && cost < fallback.cost))) fallback = candidate;
      }
      return winner ?? (size === floor ? fallback : undefined);
    };
    // Search the original max-minus-integer grid, including its exact lower bound.
    const top = atSize(maximum);
    if (top?.laid.fits || maximum <= minimum) return top;
    const bottom = atSize(minimum);
    if (!bottom?.laid.fits) return bottom;
    let best = bottom, low = 1, high = Math.ceil(maximum - minimum) - 1;
    while (low <= high) {
      const mid = Math.floor((low + high) / 2), candidate = atSize(maximum - mid);
      if (candidate?.laid.fits) { best = candidate; high = mid - 1; }
      else low = mid + 1;
    }
    return best;
  };
  let plain = attempt(tokens, false, floor)!;
  if (!plain.laid.fits && o.offCentre && area.kind === 'mask') {
    moving = true;
    const moved = attempt(tokens, false, floor)!;
    if (moved.laid.fits) plain = moved;
  }
  if (o.cjk) return plain.laid;
  const threshold = Math.max(floor, plain.laid.size * 1.1);
  if (threshold > o.max) return plain.laid;
  let best = plain;
  const widths = plain.laid.lines.map((line) => joined(line.split(' ').map((word) => metrics(word, plain.laid.size, faces, measurements)),
    metrics(' ', plain.laid.size, faces, measurements).advance).width);
  const longest = Math.max(...widths);
  const eligible = new Set(plain.laid.lines.filter((_, i) => widths[i] >= longest - 1e-6).flatMap((line) => line.split(' ')));
  // A split must improve the plain winner by 10%; only its longest lines can justify the extra work.
  for (let word = 0; word < tokens.length; word++) {
    const s = tokens[word].text;
    if (!eligible.has(s) || !/^[a-z]+$/i.test(s)) continue;
    for (let at = 3; at <= s.length - 3; at++) {
      if (!/[aeiouy]/i.test(s[at - 1]) || !/[bcdfghjklmnpqrstvwxz]/i.test(s[at])) continue;
      const parts = [...tokens.slice(0, word), { text: s.slice(0, at) + '-', breakAfter: true }, { text: s.slice(at) }, ...tokens.slice(word + 1)];
      if (best.laid.size >= o.max) return best.laid;
      const candidate = attempt(parts, true, Math.max(threshold, best.laid.size));
      if (candidate?.laid.fits && (candidate.laid.size > best.laid.size
        || (candidate.laid.size === best.laid.size && candidate.cost < best.cost))) best = candidate;
    }
  }
  return best.laid;
}

export function drawLettering(ctx: SKRSContext2D, laid: Laid, style: Style, font: string, tilt: number, measurements?: Measurements): void {
  const [x0, y0, x1, y1] = laid.rect, faces = families(font);
  ctx.save();
  try {
    ctx.translate((x0 + x1) / 2, (y0 + y1) / 2); ctx.rotate(tilt * Math.PI / 180);
    ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    ctx.lineJoin = 'round'; ctx.miterLimit = 2; ctx.lineWidth = 2 * style.outlineWidth;
    ctx.fillStyle = `rgb(${style.fill.join(',')})`;
    if (style.outline) ctx.strokeStyle = `rgb(${style.outline.join(',')})`;
    const lines = laid.lines.map((text, i) => {
      const m = metrics(text, laid.size, faces, measurements);
      return { runs: runs(text, faces), x: -(m.left + m.right) / 2,
        y: -(laid.lines.length - 1) * laid.lineHeight / 2 + i * laid.lineHeight + (m.ascent - m.descent) / 2 };
    });
    // All outlines precede all fills, including at fallback-run boundaries.
    for (const stroke of style.outline && style.outlineWidth > 0 ? [true, false] : [false]) {
      for (const line of lines) {
        let x = line.x;
        for (const run of line.runs) {
          ctx.font = `${laid.size}px ${cssFamily(run.family)}`;
          if (stroke) ctx.strokeText(run.text, x, line.y); else ctx.fillText(run.text, x, line.y);
          x += metrics(run.text, laid.size, [run.family], measurements).advance;
        }
      }
    }
  } finally { ctx.restore(); }
}

export function captionStyle(fill: Style['fill'] | null | undefined, outline: Style['outline'] | undefined, size: number, bgDark: boolean): Style {
  const chosen = fill ?? (bgDark ? [255, 255, 255] : [0, 0, 0]);
  const dark = 0.299 * chosen[0] + 0.587 * chosen[1] + 0.114 * chosen[2] < 128;
  return { fill: chosen as Style['fill'], outline: outline ?? (dark ? [255, 255, 255] : [0, 0, 0]), outlineWidth: Math.max(2, Math.round(0.12 * size)) };
}
function median(values: number[]): number {
  if (!values.length) return 0;
  values.sort((a, b) => a - b);
  const mid = Math.floor(values.length / 2);
  return values.length % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
}
export function sourceSize(blocks: [number, number, number, number][], vertical: boolean): number {
  return median(blocks.map(([x0, y0, x1, y1]) => vertical ? x1 - x0 : y1 - y0));
}
export function isVertical(blocks: [number, number, number, number][]): boolean {
  return blocks.length > 0 && sourceSize(blocks, false) >= 1.5 * sourceSize(blocks, true);
}

/** Helper blocks enclose whole regions, not individual lines/columns. Prefer ink bands to block dimensions. */
export function sourceLettering(blocks: [number, number, number, number][], characters: number, floor: number,
  ink?: { inside: Uint8Array; W: number; H: number } | null): { size: number; vertical: boolean } {
  const valid = blocks.filter(([l, t, r, b]) => r > l && b > t);
  if (!valid.length) return { size: floor, vertical: false };
  const area = valid.reduce((sum, [l, t, r, b]) => sum + (r - l) * (b - t), 0);
  // 0.45 calibrates a 126×158 / 18-character, two-column region to ~15px (the synthetic ink's column width).
  const fallback = 0.45 * Math.sqrt(area / Math.max(1, characters));
  const cap = median(valid.map(([l, t, r, b]) => Math.min(r - l, b - t))) / 2;
  const clamp = (size: number) => Math.max(floor, Math.min(cap, size));
  const widths: number[] = [], heights: number[] = [], verticalScores: number[] = [], horizontalScores: number[] = [];
  if (ink) for (const block of valid) {
    const l = Math.max(0, Math.floor(block[0])), t = Math.max(0, Math.floor(block[1]));
    const r = Math.min(ink.W, Math.ceil(block[2])), b = Math.min(ink.H, Math.ceil(block[3]));
    if (r <= l || b <= t) continue;
    const w = r - l, h = b - t, xs = new Uint32Array(w), ys = new Uint32Array(h);
    const top = new Int32Array(w).fill(h), bottom = new Int32Array(w);
    const left = new Int32Array(h).fill(w), right = new Int32Array(h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (ink.inside[(t + y) * ink.W + l + x]) {
      xs[x]++; ys[y]++;
      top[x] = Math.min(top[x], y); bottom[x] = Math.max(bottom[x], y + 1);
      left[y] = Math.min(left[y], x); right[y] = Math.max(right[y], x + 1);
    }
    const bands = (projection: Uint32Array, low: Int32Array, high: Int32Array) => {
      let peak = 0;
      for (const count of projection) peak = Math.max(peak, count);
      if (!peak) return [];
      const threshold = Math.max(1, peak * 0.15), gap = Math.max(1, Math.round(clamp(fallback) * 0.12));
      const result: { size: number; aspect: number }[] = [];
      for (let i = 0; i < projection.length;) {
        if (projection[i] < threshold) { i++; continue; }
        const start = i; let end = i + 1, lo = low[i], hi = high[i];
        for (i++; i < projection.length && i - end <= gap; i++) if (projection[i] >= threshold) {
          end = i + 1; lo = Math.min(lo, low[i]); hi = Math.max(hi, high[i]);
        }
        result.push({ size: end - start, aspect: (hi - lo) / (end - start) });
      }
      return result;
    };
    const columns = bands(xs, top, bottom), lines = bands(ys, left, right);
    const columnScore = median(columns.map((run) => run.aspect)), lineScore = median(lines.map((run) => run.aspect));
    // A grid has projections in both directions: its longer bands identify the reading direction.
    if (columnScore >= 2 && columnScore > lineScore) {
      widths.push(...columns.filter((run) => run.aspect >= 2).map((run) => run.size)); verticalScores.push(columnScore);
    } else if (lineScore >= 2 && lineScore > columnScore) {
      heights.push(...lines.filter((run) => run.aspect >= 2).map((run) => run.size)); horizontalScores.push(lineScore);
    }
  }
  if (widths.length || heights.length) {
    const vertical = median(verticalScores) > median(horizontalScores);
    return { size: clamp(median(vertical ? widths : heights)), vertical };
  }
  const size = clamp(fallback);
  // Compare character capacity at the estimate; near-square blocks with equal capacity stay horizontal.
  const vertical = median(valid.map(([l, t, r, b]) => Math.floor((b - t) / size) - Math.floor((r - l) / size))) > 0;
  return { size, vertical };
}

export const intersects = (a: Laid['rect'], b: Laid['rect']): boolean => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];
export function areaBounds(area: Area): Laid['rect'] {
  return area.kind === 'rect' ? area.box : [area.x0, area.y0, area.x0 + area.w, area.y0 + area.h];
}

/** Symmetric horizontal dilation; the initial shape is retained, including empty rows and internal gaps. */
export function* freeArea(area: Area, vertical: boolean, obstacles: Laid['rect'][], W: number, H: number,
  fits: (area: Area) => boolean, step = 8, requiredWidth?: number): Generator<Area> {
  const box = areaBounds(area);
  // A source area outside the page cannot safely hold lettering. Its own area is always available otherwise (I5): an
  // obstacle that overlaps it only stops growth; the caller checks the laid text against drawn lettering.
  if (box[0] < 0 || box[1] < 0 || box[2] > W || box[3] > H) return;
  let limit = obstacles.some((b) => intersects(box, b)) ? 0 : Math.floor(Math.min(box[0], W - box[2]));
  for (const b of obstacles) {
    if (b[1] >= box[3] || b[3] <= box[1]) continue;
    if (b[2] <= box[0]) limit = Math.min(limit, Math.floor(box[0] - b[2]));
    if (b[0] >= box[2]) limit = Math.min(limit, Math.floor(b[0] - box[2]));
  }
  const stride = Math.max(1, Math.round(step));
  let jump = requiredWidth === undefined ? stride : Math.max(stride, Math.ceil((requiredWidth - (box[2] - box[0])) / (2 * stride)) * stride);
  for (let grow = 0; ; grow = Math.min(limit, grow + jump)) {
    let next: Area;
    if (area.kind === 'rect') next = { kind: 'rect', box: [box[0] - grow, box[1], box[2] + grow, box[3]] };
    else if (!grow) next = area;
    else {
      const w = area.w + 2 * grow, inside = new Uint8Array(w * area.h);
      for (let y = 0; y < area.h; y++) {
        // Prefix counts dilate occupied pixels without filling a gap wider than the growth.
        const prefix = new Uint32Array(area.w + 1);
        for (let x = 0; x < area.w; x++) prefix[x + 1] = prefix[x] + (area.inside[y * area.w + x] ? 1 : 0);
        for (let x = 0; x < w; x++) {
          const lo = Math.max(0, x - 2 * grow), hi = Math.min(area.w, x + 1);
          if (hi > lo && prefix[hi] > prefix[lo]) inside[y * w + x] = 1;
        }
      }
      next = { kind: 'mask', x0: area.x0 - grow, y0: area.y0, w, h: area.h, inside };
    }
    yield next;
    if (!vertical || fits(next) || grow === limit) return;
    if (requiredWidth !== undefined && grow) jump *= 2;
  }
}

/** Canvas counterpart of renderPage's padded, rounded caption box and bounded growth. */
export function captionBox(text: string, anchor: Laid['rect'], obstacles: Laid['rect'][], W: number, H: number,
  o: LayoutOpts, free = false): { area: Laid['rect']; inner: Laid['rect']; laid: Laid } {
  const pad = Math.round(Math.min(anchor[2] - anchor[0], anchor[3] - anchor[1]) * 0.12) + 4;
  const caption: Laid['rect'] = [Math.max(0, anchor[0] - pad), Math.max(0, anchor[1] - pad), Math.min(W, anchor[2] + pad), Math.min(H, anchor[3] + pad)];
  const measure = (area: Laid['rect'], emergency = false, refit = false) => {
    const margin = Math.max(2, Math.round(Math.min(area[2] - area[0], area[3] - area[1]) * 0.06));
    const inner: Laid['rect'] = [area[0] + margin, area[1] + margin, area[2] - margin, area[3] - margin];
    const max = refit ? Math.max(o.floor, Math.min(Math.round(o.start * 0.9), Math.round((inner[3] - inner[1]) * 0.6))) : o.floor;
    return { area: [...area] as Laid['rect'], inner, laid: layout(text, { kind: 'rect', box: inner },
      { ...o, start: o.floor, max, outline: 0, tilt: 0, shrinkToFloor: true, cjk: o.cjk || emergency }) };
  };
  const room: Laid['rect'] = [...caption];
  const padding: Laid['rect'][] = [[caption[0], caption[1], anchor[0], caption[3]], [caption[0], caption[1], caption[2], anchor[1]],
    [anchor[2], caption[1], caption[2], caption[3]], [caption[0], anchor[3], caption[2], caption[3]]];
  for (let side = 0; side < 4; side++) if (obstacles.some((b) => intersects(padding[side], b))) room[side] = anchor[side];
  // A free box (its source already erased or covered) around a tall, narrow source would be a column of one-word lines
  // (owner, 2026-12-10). It is centred on the source instead, at most twice as tall as wide, clear of every obstacle.
  const [aw, ah] = [anchor[2] - anchor[0], anchor[3] - anchor[1]];
  if (free && ah > 2 * aw) {
    const cx = (anchor[0] + anchor[2]) / 2, cy = (anchor[1] + anchor[3]) / 2;
    for (let w = 2 * aw; w <= Math.min(W, 8 * aw); w += aw) {
      const h = Math.min(ah, H, 2 * w), x0 = Math.min(Math.max(0, cx - w / 2), W - w), y0 = Math.min(Math.max(0, cy - h / 2), H - h);
      const area: Laid['rect'] = [Math.round(x0), Math.round(y0), Math.round(x0 + w), Math.round(y0 + h)];
      const first = measure(area, false, true);
      if (!first.laid.fits) continue;
      // Shrink the box to the text (keeping its margin), still centred on the source.
      const m = first.inner[0] - area[0], tw = first.laid.width + 2 * m + 2, th = first.laid.lines.length * first.laid.lineHeight + 2 * m + 2;
      const tx = Math.min(Math.max(0, cx - tw / 2), W - tw), ty = Math.min(Math.max(0, cy - th / 2), H - th);
      const tight: Laid['rect'] = [Math.floor(tx), Math.floor(ty), Math.ceil(tx + tw), Math.ceil(ty + th)];
      const fitted = measure(tight, false, true), column = (r: Laid['rect']) => r[3] - r[1] > 2 * (r[2] - r[0]);
      const best = fitted.laid.fits && !column(fitted.area) ? fitted : first;
      if (!obstacles.some((b) => intersects(best.area, b))) return best;
    }
  }
  let chosen = measure(room, false, true);
  if (chosen.laid.fits) return chosen;
  const areaOf = (b: Laid['rect']) => (b[2] - b[0]) * (b[3] - b[1]), cap = Math.floor(W * H * 0.25);
  if (areaOf(room) > cap) for (let side = 0; side < 4; side++) room[side] = anchor[side];
  const start: Laid['rect'] = [...room];
  // Grows the given sides of `box` (doubling steps, each side until the page, the area cap or an obstacle) until the
  // word-wrapped text fits or every side is blocked.
  const grow = (box: Laid['rect'], sides: number[]) => {
    const blocked = [0, 1, 2, 3].map((side) => !sides.includes(side));
    for (let growth = 0; ; growth = Math.max(1, growth * 2)) {
      const result = measure(box);
      if (result.laid.fits || blocked.every(Boolean)) return result;
      for (let side = 0; side < 4; side++) {
        if (blocked[side]) continue;
        for (let step = Math.max(1, growth); ; step = Math.max(1, Math.floor(step / 2))) {
          const next: Laid['rect'] = [...box]; next[side] += side < 2 ? -step : step;
          if (next[0] < 0 || next[1] < 0 || next[2] > W || next[3] > H || areaOf(next) > cap || obstacles.some((b) => intersects(next, b))) {
            if (step > 1) continue;
            blocked[side] = true;
          } else box[side] = next[side];
          break;
        }
      }
    }
  };
  chosen = grow(room, [0, 1, 2, 3]);
  if (chosen.laid.fits) return measure(chosen.area, false, true);
  // M3: growing every side can spend the area cap on height. Before any break inside a word, widen the starting box
  // sideways only (same page, cap and obstacle limits); the box still covers its source.
  const wide = grow([...start], [0, 2]);
  if (wide.laid.fits) return measure(wide.area, false, true);
  // Emergency: break inside words, each break drawing a hyphen, in the fewest lines that fill the grown box's width.
  if (o.cjk) return measure(room, true);
  return { area: chosen.area, inner: chosen.inner, laid: hyphenWrap(text, chosen.inner, o) };
}

/**
 * Emergency layout at the floor size: greedy filling (the fewest lines for the width), breaking a word only when it is
 * wider than a whole line, after at least two letters and before at least two, each broken line ending in a hyphen.
 */
function hyphenWrap(text: string, inner: Laid['rect'], o: LayoutOpts): Laid {
  const faces = families(o.font), measurements = o.measurements ?? new Map(), size = o.floor, padding = 1;
  const width = (s: string) => metrics(s, size, faces, measurements).width + 2 * padding;
  const room = inner[2] - inner[0];
  const lines: string[] = [];
  let line = '', broken = false;
  for (let word of text.trim().split(/\s+/u).filter(Boolean)) {
    const joined = line ? `${line} ${word}` : word;
    if (width(joined) <= room) { line = joined; continue; }
    if (line && width(word) <= room) { lines.push(line); line = word; continue; }
    // The word is wider than a line: fill the current line's remainder (or a fresh line) with its longest prefix.
    while (width(line ? `${line} ${word}` : word) > room) {
      const chars = [...word];
      let cut = 0;
      for (let k = 2; k <= chars.length - 2; k++) {
        const head = chars.slice(0, k).join('') + '-';
        if (width(line ? `${line} ${head}` : head) <= room) cut = k; else break;
      }
      if (!cut) {
        if (line) { lines.push(line); line = ''; continue; }
        if (chars.length < 4) break; // Too short to break: it overflows the line whole.
        cut = 2; // Narrower than two letters and a hyphen: overflow, still hyphenated.
      }
      const head = chars.slice(0, cut).join('') + '-';
      lines.push(line ? `${line} ${head}` : head); line = ''; broken = true; word = chars.slice(cut).join('');
    }
    line = line ? `${line} ${word}` : word;
  }
  if (line) lines.push(line);
  const ms = lines.map((l) => metrics(l, size, faces, measurements));
  const ascent = Math.max(...ms.map((m) => m.ascent)), descent = Math.max(...ms.map((m) => m.descent));
  const lineHeight = Math.ceil(Math.max(size * 1.2, ascent + descent + 2 * padding));
  const w = Math.max(...ms.map((m) => m.width + 2 * padding)), h = ascent + descent + 2 * padding + (lines.length - 1) * lineHeight;
  const cx = (inner[0] + inner[2]) / 2, cy = (inner[1] + inner[3]) / 2;
  return { size, lines, lineHeight, width: w, height: h, fits: w <= room + 1e-6 && h <= inner[3] - inner[1] + 1e-6,
    hyphenated: broken, rect: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] };
}
