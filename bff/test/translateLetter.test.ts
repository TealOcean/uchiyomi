import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { existsSync } from 'node:fs';
import { GlobalFonts, type Canvas } from '@napi-rs/canvas';
import * as letter from '../src/lib/translate/letter';

const FONT_DIR = path.join(__dirname, 'fixtures', 'fonts');
letter.registerCanvasFonts(FONT_DIR);
const FONT = '"Comic Neue", "Noto Sans"';
const opts = { font: FONT, start: 30, floor: 12, max: 45, cjk: false, outline: 0 };
const rect = (w: number, h: number): letter.Area => ({ kind: 'rect', box: [0, 0, w, h] });
const black: letter.Style = { fill: [0, 0, 0], outline: null, outlineWidth: 0 };
function pixels(c: Canvas) { return c.getContext('2d').getImageData(0, 0, c.width, c.height).data; }
function ink(c: Canvas): [number, number][] {
  const data = pixels(c), points: [number, number][] = [];
  for (let y = 0; y < c.height; y++) for (let x = 0; x < c.width; x++) {
    if (data[(y * c.width + x) * 4 + 3]) points.push([x, y]);
  }
  return points;
}

test('package loads and draws', () => {
  letter.registerCanvasFonts(FONT_DIR);
  letter.registerCanvasFonts(path.join(FONT_DIR, '.'));
  assert.ok(GlobalFonts.has('Comic Neue'));
  const c = letter.canvasFor(40, 40), ctx = c.getContext('2d');
  ctx.fillStyle = 'white'; ctx.fillRect(0, 0, 40, 40);
  const laid = letter.layout('A', rect(40, 40), { ...opts, start: 24, max: 24 });
  letter.drawLettering(ctx, laid, black, FONT, 0);
  assert.ok(pixels(c).some((v, i) => i % 4 !== 3 && v < 200));
});

test('largest fitting size wins and grows past start up to max', () => {
  const laid = letter.layout('Hello', rect(500, 300), opts);
  assert.equal(laid.size, 45); assert.equal(laid.fits, true);
  assert.equal(laid.hyphenated, false);
});

test('a single line fits by its ink height, not its baseline advance', () => {
  const laid = letter.layout('HI', rect(200, 24), { ...opts, max: 30 });
  assert.equal(laid.size, 30); assert.equal(laid.fits, true);
  const c = letter.canvasFor(200, 24);
  letter.drawLettering(c.getContext('2d'), laid, black, FONT, 0);
  assert.ok(ink(c).length > 50);
});

test('shrinks no lower than half the start or the floor', () => {
  for (const floor of [12, 24]) {
    const laid = letter.layout('extraordinarilylongwordthatcannotfit', rect(20, 12), { ...opts, floor });
    assert.equal(laid.size, Math.max(floor, 15));
    assert.equal(laid.fits, false);
  }
});

test('lines are balanced', () => {
  const laid = letter.layout('aaa bbb ccc ddd', rect(130, 80), { ...opts, start: 30, floor: 30, max: 30 });
  assert.equal(laid.fits, true);
  assert.deepEqual(laid.lines.map((s) => s.split(' ').length), [2, 2]);
});

test('the cheapest fitting line count wins', () => {
  const laid = letter.layout('aaa bbb ccc ddd', rect(400, 200), { ...opts, start: 30, floor: 30, max: 30 });
  assert.equal(laid.fits, true);
  assert.deepEqual(laid.lines, ['aaa', 'bbb', 'ccc', 'ddd']);
});

test('a floor layout minimises overflowing pixels when no line count fits', () => {
  const laid = letter.layout('aaa bbb ccc ddd', rect(20, 200), { ...opts, start: 30, floor: 30, max: 30 });
  assert.equal(laid.fits, false); assert.equal(laid.size, 30);
  assert.deepEqual(laid.lines, ['aaa', 'bbb', 'ccc', 'ddd']);
});

test('ink stays inside an elliptical mask', () => {
  const w = 260, h = 190, inside = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (((x + 0.5 - w / 2) / 118) ** 2 + ((y + 0.5 - h / 2) / 82) ** 2 <= 1) inside[y * w + x] = 1;
  }
  const area: letter.Area = { kind: 'mask', x0: 17, y0: 11, w, h, inside };
  const laid = letter.layout('one two three four five six', area, { ...opts, outline: 3 });
  assert.equal(laid.fits, true);
  const c = letter.canvasFor(300, 220);
  letter.drawLettering(c.getContext('2d'), laid, { ...black, outline: [255, 255, 255], outlineWidth: 3 * laid.size / opts.start }, FONT, 0);
  const points = ink(c); assert.ok(points.length > 200);
  for (const [x, y] of points) assert.equal(inside[(y - 11) * w + x - 17], 1, `ink outside mask at ${x},${y}`);
});

test('mask placement uses its inside centroid and rejects holes in covered rows', () => {
  const inside = new Uint8Array(100 * 60);
  for (let y = 0; y < 60; y++) inside.fill(1, y * 100, y * 100 + 30);
  const laid = letter.layout('HI', { kind: 'mask', x0: 100, y0: 200, w: 100, h: 60, inside },
    { ...opts, start: 12, floor: 12, max: 12 });
  assert.equal(laid.fits, true);
  assert.equal((laid.rect[0] + laid.rect[2]) / 2, 115);
  assert.equal((laid.rect[1] + laid.rect[3]) / 2, 230);
  const hole = new Uint8Array(100 * 60).fill(1);
  for (let y = 0; y < 60; y++) hole[y * 100 + 50] = 0;
  const blocked = letter.layout('HI', { kind: 'mask', x0: 0, y0: 0, w: 100, h: 60, inside: hole },
    { ...opts, start: 30, floor: 30, max: 30 });
  assert.equal(blocked.fits, false);
});

test('hyphenates only at a 10% gain', () => {
  const gained = letter.layout('celebration', rect(110, 100), { ...opts, start: 36, max: 54 });
  assert.equal(gained.hyphenated, true); assert.ok(gained.lines.some((s) => s.endsWith('-')));
  const whole = letter.layout('celebration', rect(260, 100), { ...opts, start: 36, max: 54 });
  assert.equal(whole.hyphenated, false);
  assert.deepEqual(whole.lines, ['celebration']);
  // Whole-word ink fits at 49 px; the split reaches only 51 px in this height (a gain below 10%).
  const marginal = letter.layout('celebration', rect(230, 100), { ...opts, start: 36, max: 54 });
  assert.equal(marginal.size, 49); assert.equal(marginal.hyphenated, false);
  assert.deepEqual(marginal.lines, ['celebration']);
});

test('cjk breaks between characters', () => {
  const laid = letter.layout('日本語中文', rect(65, 160), { ...opts, cjk: true, start: 30, max: 30 });
  assert.equal(laid.fits, true); assert.ok(laid.lines.length > 1);
  assert.equal(laid.lines.join(''), '日本語中文');
});

test('runs fall back per character', (t) => {
  if (!existsSync(path.join(FONT_DIR, 'NotoSans.ttf'))) return t.skip('NotoSans.ttf pack fixture is missing');
  t.diagnostic('The supplied fonts lack ✓; it uses the final fallback. Ω verifies actual Noto Sans coverage.');
  assert.deepEqual(letter.runs('Hi ✓', ['Comic Neue', 'Noto Sans']), [
    { text: 'Hi ', family: 'Comic Neue' }, { text: '✓', family: 'Noto Sans' },
  ]);
  // The supplied Noto Sans cmap lacks ✓ too. Ω is covered by Noto Sans and absent from Comic Neue.
  assert.deepEqual(letter.runs('Hi Ω!', ['Comic Neue', 'Noto Sans']), [
    { text: 'Hi ', family: 'Comic Neue' }, { text: 'Ω', family: 'Noto Sans' }, { text: '!', family: 'Comic Neue' },
  ]);
});

test('pool reuses objects, clears pixels and context state, and enforces the pixel budget', () => {
  const objects = new Set<Canvas>();
  for (const [w, h] of [[81, 93], [91, 83], [101, 73], [81, 93]]) {
    const c = letter.canvasFor(w, h); objects.add(c);
    assert.equal(c.width, w); assert.equal(c.height, h);
    assert.equal(ink(c).length, 0);
    const ctx = c.getContext('2d');
    assert.equal(ctx.globalAlpha, 1);
    ctx.fillRect(0, 0, 10, 10); ctx.globalAlpha = 0.2;
    ctx.translate(7, 7); ctx.beginPath(); ctx.rect(0, 0, 1, 1); ctx.clip();
  }
  assert.ok(objects.size <= 2);
  const c = letter.canvasFor(81, 93), ctx = c.getContext('2d');
  ctx.fillRect(0, 0, 2, 2); assert.equal(pixels(c)[3], 255);
  assert.throws(() => letter.canvasFor(4097, 4096), { name: 'CanvasTooLarge' });
  const full = letter.canvasFor(4096, 4096);
  const allocated = [...objects].reduce((sum, item) => sum + item.width * item.height * 4, 0);
  assert.ok(allocated <= 64 * 1024 * 1024);
  assert.equal(full.width, 4096);
  letter.canvasFor(40, 40);
});

function memoryPages(sizes: number[][], count: number, limit: number, diagnostic: (s: string) => void) {
  for (const [w, h] of sizes) {
    const c = letter.canvasFor(w, h); c.getContext('2d').fillRect(0, 0, w, h);
  }
  global.gc?.(); const before = process.memoryUsage().rss;
  let peak = before;
  for (let i = 0; i < count; i++) {
    const [w, h] = sizes[i % sizes.length], c = letter.canvasFor(w, h);
    const ctx = c.getContext('2d');
    ctx.fillStyle = 'white'; ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = 'black'; ctx.font = `40px ${FONT}`; ctx.fillText('Synthetic page', 50, 100);
    global.gc?.(); peak = Math.max(peak, process.memoryUsage().rss);
  }
  diagnostic(`RSS peak growth: ${peak - before} bytes; gc exposed: ${!!global.gc}`);
  assert.ok(peak - before < limit, `RSS grew by ${peak - before} bytes`);
}

test('pooled canvases do not grow memory', (t) => {
  memoryPages([[1414, 2000]], 60, 150 * 1024 * 1024, (s) => t.diagnostic(s));
});

test('bounded pool stays flat across mixed sizes', (t) => {
  memoryPages([[800, 1100], [1000, 1400], [1200, 1700], [1414, 2000], [1500, 2200], [1600, 2400], [1800, 2600]],
    300, 200 * 1024 * 1024, (s) => t.diagnostic(s));
});

test('outline is drawn under the fill', () => {
  const c = letter.canvasFor(250, 140), ctx = c.getContext('2d');
  ctx.fillStyle = 'rgb(128,128,128)'; ctx.fillRect(0, 0, 250, 140);
  const laid = letter.layout('HI', rect(250, 140), { ...opts, start: 70, max: 70, outline: 5 });
  letter.drawLettering(ctx, laid, { fill: [255, 255, 255], outline: [0, 0, 0], outlineWidth: 5 }, FONT, 0);
  const data = pixels(c);
  // Grey can also be an antialiased black/white boundary. A transparent silhouette distinguishes the outer edge.
  const silhouette = letter.canvasFor(250, 140);
  letter.drawLettering(silhouette.getContext('2d'), laid, { fill: [0, 0, 0], outline: [0, 0, 0], outlineWidth: 5 }, FONT, 0);
  const shape = pixels(silhouette); let whites = 0, blacks = 0;
  for (let y = 1; y < 139; y++) for (let x = 1; x < 249; x++) {
    const k = (y * 250 + x) * 4;
    if (data[k] < 10) blacks++;
    if (data[k] > 245) {
      whites++;
      for (const offset of [-250, 250, -1, 1]) {
        assert.equal(shape[k + offset * 4 + 3], 255, 'white fill touches transparent outer edge');
      }
    }
  }
  assert.ok(whites > 100); assert.ok(blacks > 100);
});

test('tilt rotates the block', () => {
  const c = letter.canvasFor(600, 300);
  const laid = letter.layout('IIIIIIIIIIIIIIII', rect(600, 300), { ...opts, start: 50, max: 50 });
  letter.drawLettering(c.getContext('2d'), laid, black, FONT, 20);
  const points = ink(c); assert.ok(points.length > 200);
  const mx = points.reduce((s, p) => s + p[0], 0) / points.length;
  const my = points.reduce((s, p) => s + p[1], 0) / points.length;
  let xx = 0, yy = 0, xy = 0;
  for (const [x, y] of points) { xx += (x - mx) ** 2; yy += (y - my) ** 2; xy += (x - mx) * (y - my); }
  const angle = Math.atan2(2 * xy, xx - yy) * 90 / Math.PI;
  assert.ok(Math.abs(angle - 20) < 2, `principal axis ${angle} degrees`);
});

test('captionStyle defaults', () => {
  assert.deepEqual(letter.captionStyle(null, undefined, 10, false), { fill: [0, 0, 0], outline: [255, 255, 255], outlineWidth: 2 });
  assert.deepEqual(letter.captionStyle(undefined, null, 40, true), { fill: [255, 255, 255], outline: [0, 0, 0], outlineWidth: 5 });
  assert.deepEqual(letter.captionStyle([10, 20, 30], [80, 90, 100], 40, true), { fill: [10, 20, 30], outline: [80, 90, 100], outlineWidth: 5 });
  assert.deepEqual(letter.captionStyle([250, 240, 230], null, 10, false).outline, [0, 0, 0]);
});

test('sourceSize and isVertical', () => {
  const blocks: [number, number, number, number][] = [[0, 0, 10, 30], [20, 0, 40, 50], [50, 0, 80, 70]];
  assert.equal(letter.sourceSize(blocks, true), 20); assert.equal(letter.sourceSize(blocks, false), 50);
  assert.equal(letter.isVertical(blocks), true);
  assert.equal(letter.sourceSize([], false), 0); assert.equal(letter.isVertical([]), false);
  assert.equal(letter.sourceSize([[0, 0, 10, 20], [0, 0, 20, 40]], true), 15);
  assert.equal(letter.isVertical([[0, 0, 20, 29]]), false);
  assert.equal(letter.isVertical([[0, 0, 20, 30]]), true);
});

// Rejects using the whole region's short side, and confusing character gaps with line gaps.
function sourceInk(w: number, h: number, glyphs: [number, number, number, number][]) {
  const inside = new Uint8Array(w * h);
  for (const [l, t, r, b] of glyphs) for (let y = t; y < b; y++) inside.fill(1, y * w + l, y * w + r);
  return { inside, W: w, H: h };
}
for (const columns of [2, 3]) {
  test(`source lettering estimates ${columns} vertical columns in one block`, () => {
    const glyphs: [number, number, number, number][] = [];
    for (let col = 0; col < columns; col++) for (let row = 0; row < 9; row++)
      glyphs.push([8 + col * 40, 8 + row * 16, 22 + col * 40, 22 + row * 16]);
    assert.deepEqual(letter.sourceLettering([[0, 0, 126, 158]], 9 * columns, 12, sourceInk(126, 158, glyphs)),
      { size: 14, vertical: true });
  });
}
for (const lines of [1, 3]) {
  test(`source lettering estimates ${lines} horizontal lines in one block`, () => {
    const glyphs: [number, number, number, number][] = [];
    for (let row = 0; row < lines; row++) for (let col = 0; col < 8; col++)
      glyphs.push([8 + col * 16, 8 + row * 30, 22 + col * 16, 22 + row * 30]);
    assert.deepEqual(letter.sourceLettering([[0, 0, 150, 100]], 8 * lines, 12, sourceInk(150, 100, glyphs)),
      { size: 14, vertical: false });
  });
}
test('source lettering falls back to area per character without clear ink and respects floor and short-side cap', () => {
  const blocks: [number, number, number, number][] = [[0, 0, 126, 158]];
  const fallback = letter.sourceLettering(blocks, 18, 12);
  assert.ok(Math.abs(fallback.size - 14.965460) < 0.001);
  assert.equal(fallback.vertical, true);
  assert.deepEqual(letter.sourceLettering(blocks, 18, 12, sourceInk(126, 158, [])), fallback);
  assert.deepEqual(letter.sourceLettering([[0, 0, 100, 20]], 1, 12), { size: 12, vertical: false });
  assert.deepEqual(letter.sourceLettering([[0, 0, 100, 20]], 1, 8), { size: 10, vertical: false });
  assert.deepEqual(letter.sourceLettering([[0, 0, 100, 20]], 1000, 8), { size: 8, vertical: false });
  assert.deepEqual(letter.sourceLettering([], 0, 12), { size: 12, vertical: false });
});

test('source lettering crops projections to each block and takes the median column width', () => {
  const glyphs: [number, number, number, number][] = [[10, 10, 24, 130], [50, 10, 70, 130], [90, 10, 116, 130],
    [0, 140, 150, 150]]; // unrelated ink outside all blocks
  assert.deepEqual(letter.sourceLettering([[8, 8, 38, 132], [45, 8, 87, 132], [88, 8, 144, 132]], 24, 12,
    sourceInk(150, 150, glyphs)), { size: 20, vertical: true });
});

test('freeArea widens about the centre in steps, stopping at fits, obstacles and page edges', () => {
  const base: letter.Area = { kind: 'rect', box: [80, 30, 100, 130] };
  const areas = [...letter.freeArea(base, true, [[150, 20, 180, 140]], 200, 160, () => false, 10)];
  assert.deepEqual(areas[0], base);
  assert.deepEqual(areas.at(-1), { kind: 'rect', box: [30, 30, 150, 130] });
  const stopped = [...letter.freeArea(base, true, [], 200, 160, (a) => a.kind === 'rect' && a.box[2] - a.box[0] >= 60, 10)];
  assert.deepEqual(stopped.at(-1), { kind: 'rect', box: [60, 30, 120, 130] });
  const edge = [...letter.freeArea(base, true, [], 110, 160, () => false, 10)];
  assert.deepEqual(edge.at(-1), { kind: 'rect', box: [70, 30, 110, 130] });
  assert.deepEqual([...letter.freeArea(base, false, [], 200, 160, () => false)], [base]);
});

test('freeArea preserves mask rows and holes while widening and respects already drawn bounds', () => {
  const inside = new Uint8Array([0, 1, 0, 0, 1, 0]);
  const base: letter.Area = { kind: 'mask', x0: 10, y0: 10, w: 3, h: 2, inside };
  const areas = [...letter.freeArea(base, true, [[15, 10, 18, 12]], 30, 30, () => false, 1)];
  const last = areas.at(-1)!;
  assert.equal(last.kind, 'mask');
  if (last.kind === 'mask') {
    assert.equal(last.x0, 8); assert.equal(last.w, 7);
    assert.deepEqual([...last.inside.slice(0, 7)], [0, 1, 1, 1, 1, 1, 0]);
  }
});

test('a canvas caption box discards padding that would paint over earlier lettering even when its text fits', () => {
  const box = letter.captionBox('HI', [100, 50, 180, 100], [[80, 40, 99, 110]], 300, 180, opts);
  assert.ok(box.laid.fits);
  assert.equal(box.area[0], 100, 'padding beside earlier lettering is discarded');
  assert.ok(!letter.intersects(box.area, [80, 40, 99, 110]));
});

// fix-b1d: a lopsided room whose wide band is off the centroid.
test('a block that overflows when centred fits off centre, every line inside the mask', () => {
  const w = 200, h = 120, inside = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (y < 30 || (x >= 85 && x < 115)) inside[y * w + x] = 1;
  const area: letter.Area = { kind: 'mask', x0: 0, y0: 0, w, h, inside };
  const o = { ...opts, start: 20, floor: 20, max: 20 };
  assert.equal(letter.layout('HELLO WORLD', area, o).fits, false);
  const laid = letter.layout('HELLO WORLD', area, { ...o, offCentre: true });
  assert.equal(laid.fits, true);
  const c = letter.canvasFor(w, h);
  letter.drawLettering(c.getContext('2d'), laid, black, FONT, 0);
  const points = ink(c); assert.ok(points.length > 50);
  for (const [x, y] of points) assert.equal(inside[y * w + x], 1, `ink outside mask at ${x},${y}`);
});

// M3 (review-1): the emergency box fills its width in the fewest lines, and a break inside a word draws a hyphen.
test('an emergency caption box breaks a word too long for any box in the fewest lines, with hyphens', () => {
  const word = 'SUPERCALIFRAGILISTICEXPIALIDOCIOUSSUPERCALIFRAGILISTIC';
  for (const floor of [18, 21]) {
    const box = letter.captionBox(word, [100, 100, 160, 130], [], 600, 800, { ...opts, floor });
    assert.ok(box.laid.lines.length <= 2, `${floor} px: ${box.laid.lines.length} lines`);
    assert.equal(box.laid.lines.join('').replace(/-/g, ''), word);
    for (const line of box.laid.lines.slice(0, -1)) assert.ok(line.endsWith('-'), `${floor} px: a broken line ends with a hyphen`);
    assert.ok(box.laid.width <= box.inner[2] - box.inner[0] + 1e-6);
  }
});
test('a short multi-word text in a narrow box widens the box rather than break inside a word', () => {
  // A tall narrow source on a short page: growing every side reaches the area cap before the box is wide enough.
  const text = 'WONDERFUL EXTRAORDINARY';
  const box = letter.captionBox(text, [280, 100, 300, 300], [], 600, 400, { ...opts, floor: 21 });
  assert.deepEqual(box.laid.lines.flatMap((line) => line.split(' ')), text.split(' '));
  assert.ok(box.laid.fits);
  assert.ok(box.area[0] <= 280 && box.area[1] <= 100 && box.area[2] >= 300 && box.area[3] >= 300, 'the box still covers its source');
});
