import { afterEach, beforeEach, test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import sharp from 'sharp';
import * as renderer from '../src/lib/translate/render';
import { renderVisionPage } from '../src/lib/translate/renderVision';
import { resetLetteringFontsForTest } from '../src/lib/translate/fonts';
import type { Patch, Rle } from '../src/lib/translate/vision';

const W = 640, H = 400, FONT_DIR = path.join(__dirname, 'fixtures/fonts');
type Box = renderer.Region['box'];
const SETTINGS = ['TRANSLATE_FONT_DIALOGUE', 'TRANSLATE_FONT_CAPTION'] as const;
let saved: (string | undefined)[];
beforeEach(() => {
  saved = SETTINGS.map((key) => process.env[key]);
  for (const key of SETTINGS) process.env[key] = path.join(FONT_DIR, 'Bangers-Regular.ttf');
  resetLetteringFontsForTest();
});
afterEach(() => {
  SETTINGS.forEach((key, i) => {
    if (saved[i] === undefined) delete process.env[key]; else process.env[key] = saved[i];
  });
  resetLetteringFontsForTest();
});

function mask(inside: (x: number, y: number) => boolean): Rle {
  const counts: number[] = []; let previous = false, run = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const next = inside(x, y);
    if (next !== previous) { counts.push(run); previous = next; run = 0; }
    run++;
  }
  counts.push(run); return { size: [H, W], counts };
}
const inside = (x: number, y: number) => ((x + 0.5 - 320) / 220) ** 2 + ((y + 0.5 - 200) / 120) ** 2 < 1;
const within = (x: number, y: number, b: Box, pad = 0) => x >= b[0] - pad && x < b[2] + pad && y >= b[1] - pad && y < b[3] + pad;
function bubble(text = 'HELLO THERE', box: Box = [280, 160, 360, 200]): renderer.Region {
  return { box, text, source: 'source dialogue', letter: 40,
    vision: { id: 'bubble', cls: 'bubble', shape: mask(inside), ink: mask((x, y) => within(x, y, box)),
      blocks: [box], fill: [0, 0, 0], outline: null, tilt: 0 } };
}
async function draw(regions: renderer.Region[], shade = 255, pattern = false, patches: Patch[] = []) {
  const before = Buffer.alloc(W * H * 3);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let value = shade - (pattern && (x + y) % 8 < 4 ? 30 : 0);
    if (regions.some((r) => r.vision?.cls === 'bubble' && r.vision.blocks.some((b) => within(x, y, b)))) value = shade < 110 ? 230 : 20;
    const k = (y * W + x) * 3; before[k] = before[k + 1] = before[k + 2] = value;
  }
  const bytes = await sharp(before, { raw: { width: W, height: H, channels: 3 } }).png().toBuffer();
  const report: renderer.GroupReport[] = [];
  const output = await renderVisionPage(bytes, regions, patches, 'en', FONT_DIR, report);
  const pixels = await sharp(output.buffer).removeAlpha().raw().toBuffer();
  return { before, pixels, report, output };
}
function pixelsMatching(data: Buffer, matches: (rgb: number[]) => boolean, box: Box = [0, 0, W, H]) {
  const found: [number, number][] = [];
  for (let y = Math.max(0, Math.floor(box[1])); y < Math.min(H, Math.ceil(box[3])); y++)
    for (let x = Math.max(0, Math.floor(box[0])); x < Math.min(W, Math.ceil(box[2])); x++) {
      const k = (y * W + x) * 3;
      if (matches([data[k], data[k + 1], data[k + 2]])) found.push([x, y]);
    }
  return found;
}

// Catches rectangular fitting, or drawing an outline without including it in the mask fit.
test('bubble text stays inside its shape', async () => {
  const r = bubble('BALANCED LINES STAY INSIDE THIS ELLIPTICAL BUBBLE'); r.vision!.outline = [80, 0, 0];
  const { pixels, before, report } = await draw([r]);
  assert.notEqual(report[0].outcome, 'boxed');
  let english = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const k = (y * W + x) * 3;
    const erased = inside(x, y) && within(x, y, r.box, 3);
    if (erased || pixels.subarray(k, k + 3).equals(before.subarray(k, k + 3))) continue;
    english++;
    assert.ok(inside(x, y), `English outside shape at ${x},${y}`);
    // 6% of the ellipse's 240-pixel shorter dimension rounds to 14 pixels.
    for (const dx of [-14, 14]) for (const dy of [-14, 14]) assert.ok(inside(x + dx, y + dy), 'English keeps the inner margin');
  }
  assert.ok(english > 100, 'English changes pixels beyond the source erase');
});

test('bubble text is never below the floor', async () => {
  const r = bubble('This is a very long English translation that cannot fit into the little source bubble', [300, 180, 340, 200]);
  r.vision!.shape = mask((x, y) => ((x - 320) / 35) ** 2 + ((y - 190) / 25) ** 2 < 1);
  const { report } = await draw([r]);
  assert.ok(report[0].outcome === 'boxed' || report[0].size! >= renderer.sizeFloor(W, H));
  assert.ok(report[0].size! >= renderer.sizeFloor(W, H));
  assert.ok(report[0].textRect && report[0].room);
});

test('a bubble with no room goes to the caption box', async () => {
  const r = bubble('A BUBBLE NEEDING A BOX', [300, 180, 340, 200]);
  r.vision!.blocks = [];
  r.vision!.ink = mask(() => false);
  r.vision!.shape = mask((x, y) => x >= 310 && x < 313 && y >= 190 && y < 193);
  const { report, pixels, before } = await draw([r], 210, true);
  assert.equal(report[0].outcome, 'boxed');
  assert.ok(report[0].paint && report[0].textRect && report[0].room);
  const box = report[0].paint!;
  let painted = 0;
  for (const [x, y] of pixelsMatching(pixels, (rgb) => rgb[0] === 210, box))
    if (before[(y * W + x) * 3] !== 210 && !within(x, y, report[0].textRect!)) painted++;
  assert.ok(painted > 100, 'a solid background-colour box covers the patterned art');
});

test('a dark bubble gets light text', async () => {
  const r = bubble(); r.vision!.fill = [20, 20, 20];
  const { report, pixels } = await draw([r], 0);
  assert.equal(report[0].dark, true); assert.notEqual(report[0].outcome, 'boxed');
  assert.ok(pixelsMatching(pixels, (rgb) => rgb.every((v) => v > 245), report[0].textRect!).length > 100);
});

test('dialogue fills the bubble', async () => {
  const { report } = await draw([bubble('HI')]);
  assert.equal(report[0].outcome, 'fit');
  assert.ok(report[0].size! > 40 && report[0].size! <= 60, `size ${report[0].size}`);
});

test('a bubble that shrinks is reported as scaled and stays above half its start', async () => {
  const r = bubble('HELLO THERE', [270, 150, 370, 230]);
  r.vision!.shape = mask((x, y) => ((x - 320) / 110) ** 2 + ((y - 200) / 75) ** 2 < 1);
  const { report } = await draw([r]);
  assert.equal(report[0].outcome, 'scaled');
  assert.ok(report[0].size! >= 40 && report[0].size! < 80, `size ${report[0].size}`);
  assert.equal(report[0].paint, null);
});

test('a bubble that would need to shrink below half its start is boxed', async () => {
  const r = bubble('HI', [270, 150, 370, 230]);
  r.vision!.shape = mask((x, y) => ((x - 320) / 15) ** 2 + ((y - 200) / 12) ** 2 < 1);
  const { report } = await draw([r]);
  assert.equal(report[0].outcome, 'boxed');
  assert.ok(report[0].size! >= renderer.sizeFloor(W, H));
});

test('small and vertical source blocks set the dialogue growth cap', async () => {
  for (const [box, cap] of [[[300, 180, 340, 188], 12], [[300, 120, 320, 260], 30]] as [Box, number][]) {
    const { report } = await draw([bubble('HI', box)]);
    assert.equal(report[0].outcome, 'fit');
    assert.equal(report[0].size, cap);
  }
});

test('source fill is kept when it stands out', async () => {
  const r = bubble(); r.vision!.fill = [128, 0, 0];
  const { pixels, report } = await draw([r]);
  assert.notEqual(report[0].outcome, 'boxed');
  assert.ok(pixelsMatching(pixels, ([red, green, blue]) => red === 128 && green === 0 && blue === 0, report[0].textRect!).length > 100);
});

test('source fill needs a luminance gap of at least sixty', async () => {
  for (const [value, expected] of [[195, 195], [196, 0]]) {
    const r = bubble(); r.vision!.fill = [value, value, value];
    const { pixels, report } = await draw([r]);
    assert.ok(pixelsMatching(pixels, (rgb) => rgb.every((v) => v === expected), report[0].textRect!).length > 100,
      `source luminance ${value} should draw ${expected}`);
  }
});

test('captions avoid the bubble lettering beyond its source box', async () => {
  const r = bubble('WWWWWWWWW', [270, 100, 370, 180]);
  const caption: renderer.Region = { box: [530, 160, 550, 240], text: 'WWWWWWWWW', source: 'caption', letter: 20,
    vision: { id: 'caption', cls: 'caption', ink: mask(() => false), blocks: [[530, 160, 550, 240]],
      fill: [0, 0, 0], outline: null, tilt: 0 } };
  const patch: Patch = { regionId: 'caption', x: 530, y: 160, w: 20, h: 80,
    png: await sharp({ create: { width: 20, height: 80, channels: 3, background: '#aaaaaa' } }).png().toBuffer() };
  const withoutText = await draw([{ ...r, text: '' }, caption], 255, false, [patch]);
  assert.equal(withoutText.report[0].outcome, 'art', 'the source box alone leaves room for this caption');
  const { report } = await draw([caption, r], 255, false, [patch]);
  assert.equal(report[0].outcome, 'scaled');
  assert.equal(report[1].outcome, 'boxed', 'the drawn bubble claims more space than its source');
  const a = report[0].textRect!, b = report[1].paint!;
  assert.ok(a[2] <= b[0] || a[0] >= b[2] || a[3] <= b[1] || a[1] >= b[3], 'caption box avoids the bubble ink');
});

test('outline only when the source had one', async () => {
  const r = bubble('IIIIIIII'); r.vision!.fill = [128, 0, 0];
  const plain = await draw([r], 210); r.vision!.outline = [0, 0, 255];
  const outlined = await draw([r], 210);
  for (const [x, y] of pixelsMatching(plain.pixels, (rgb) => rgb.some((v) => v !== 210), plain.report[0].textRect!)) {
    const k = (y * W + x) * 3, red = plain.pixels[k], green = plain.pixels[k + 1], blue = plain.pixels[k + 2];
    // Native premultiplied-alpha quantization plus final RGB blending can round twice.
    assert.ok(red >= 128 && red <= 210 && green === blue && Math.abs(red - 128 - 82 * green / 210) <= 2,
      `without an outline every ink pixel blends only the red fill and the grey background: ${red},${green},${blue} at ${x},${y}`);
  }
  assert.equal(pixelsMatching(plain.pixels, ([red, green, blue]) => blue > 200 && red < 20 && green < 20).length, 0);
  const ring = pixelsMatching(outlined.pixels, ([red, green, blue]) => blue > 200 && red < 20 && green < 20);
  const fill = pixelsMatching(outlined.pixels, ([red, green, blue]) => red === 128 && green === 0 && blue === 0);
  assert.ok(ring.length > 100 && fill.length > 100, 'source outline and fill are both drawn');
  // Flood through non-blue pixels: solid red glyph interiors must be enclosed by the blue ring.
  const seen = new Uint8Array(W * H), queue = [0]; seen[0] = 1;
  for (let i = 0; i < queue.length; i++) {
    const k = queue[i], x = k % W, y = Math.floor(k / W);
    for (const [xx, yy] of [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]) {
      if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
      const next = yy * W + xx, at = next * 3;
      if (seen[next] || (outlined.pixels[at + 2] > 200 && outlined.pixels[at] < 20)) continue;
      seen[next] = 1; queue.push(next);
    }
  }
  for (const [x, y] of fill) assert.equal(seen[y * W + x], 0, 'fill is enclosed by the source outline');
});

test('a helper page never calls renderPage', async (t) => {
  // tsx exposes non-configurable export getters. Stub the dependency at the CommonJS load boundary instead.
  const spy = t.mock.fn(() => { throw new Error('helper page called renderPage'); });
  const loader = require('node:module') as { _load: (name: string, ...args: unknown[]) => unknown };
  const load = loader._load;
  const filename = require.resolve('../src/lib/translate/renderVision'), cached = require.cache[filename];
  delete require.cache[filename];
  t.after(() => { require.cache[filename] = cached; });
  const stub = t.mock.method(loader, '_load', (name: string, ...args: unknown[]) =>
    name === './render' ? { ...renderer, renderPage: spy } : load(name, ...args));
  const isolated = require(filename) as typeof import('../src/lib/translate/renderVision');
  stub.mock.restore();
  const fit = bubble(), fallback = bubble('BOXED', [20, 20, 65, 45]);
  fallback.vision!.id = 'fallback'; delete fallback.vision!.shape;
  const caption: renderer.Region = { box: [100, 315, 500, 385], text: 'ON THE ART', source: 'caption', letter: 30,
    vision: { id: 'caption', cls: 'caption', ink: mask(() => false), blocks: [[100, 320, 500, 350]],
      fill: [0, 0, 0], outline: null, tilt: 0 } };
  const patch: Patch = { regionId: 'caption', x: 100, y: 315, w: 400, h: 70,
    png: await sharp({ create: { width: 400, height: 70, channels: 3, background: '#aaaaaa' } }).png().toBuffer() };
  const leftover: renderer.Region = { box: [20, 320, 80, 350], text: 'LEFTOVER', source: 'unannotated region', letter: 20 };
  const bytes = await sharp({ create: { width: W, height: H, channels: 3, background: '#ffffff' } }).png().toBuffer();
  const report: renderer.GroupReport[] = [];
  await isolated.renderVisionPage(bytes, [fallback, caption, fit, leftover], [patch], 'en', FONT_DIR, report);
  assert.equal(spy.mock.callCount(), 0);
  assert.deepEqual(report.map((entry) => [entry.text, entry.outcome]),
    [['HELLO THERE', 'fit'], ['ON THE ART', 'art'], ['BOXED', 'boxed'], ['LEFTOVER', 'boxed']]);
  assert.ok(report.every((entry) => entry.size && entry.textRect && entry.room));
});

test('render version invalidates the previous helper-page images', () => {
  assert.equal(renderer.RENDER_VERSION, 5);
});
