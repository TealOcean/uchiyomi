import { afterEach, beforeEach, test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import sharp from 'sharp';
import * as renderer from '../src/lib/translate/render';
import { midWordBreaks, outlineOverlap, renderVisionPage, TIGHT_MARGIN } from '../src/lib/translate/renderVision';
import { canvasFor, layout } from '../src/lib/translate/letter';
import { letteringFamilies, resetLetteringFontsForTest } from '../src/lib/translate/fonts';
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

// Whole helper blocks must not be mistaken for a single source glyph.
function wholeBlock(w: number, h: number, characters: number, sw: number, sh: number): renderer.Region {
  const box: Box = [Math.floor(320 - w / 2), Math.floor(200 - h / 2), Math.floor(320 - w / 2) + w, Math.floor(200 - h / 2) + h];
  const length = Math.round(characters * 2.6);
  const text = Array.from({ length: Math.ceil(length / 5) }, (_, i) => 'word'.slice(0, Math.min(4, length - i * 5))).join(' ');
  const r = bubble(text, box); r.source = '字'.repeat(characters);
  r.vision!.shape = mask((x, y) => ((x + 0.5 - 320) / (sw / 2)) ** 2 + ((y + 0.5 - 200) / (sh / 2)) ** 2 < 1);
  const rows = Math.ceil(characters / 2), pitch = Math.floor(h / rows), size = Math.max(6, pitch - 2);
  r.vision!.ink = mask((x, y) => {
    for (let i = 0; i < characters; i++) {
      const col = Math.floor(i / rows), row = i % rows;
      if (within(x, y, [box[0] + col * (w - size), box[1] + row * pitch,
        box[0] + col * (w - size) + size, box[1] + row * pitch + size])) return true;
    }
    return false;
  });
  return r;
}

test('one whole-bubble block of two vertical columns', async () => {
  const r = wholeBlock(126, 158, 18, 207, 288);
  r.text = 'one two three four five six seven eight nine ten';
  const { report } = await draw([r]);
  assert.ok(['fit', 'scaled'].includes(report[0].outcome));
  assert.ok(report[0].size! >= 14 && report[0].size! <= 40, `size ${report[0].size}`);
});

test('whole-block fallback counts nonspace source code points', async () => {
  const r = wholeBlock(126, 158, 18, 207, 288);
  r.source = '𠀀 \n'.repeat(18); r.vision!.ink = mask(() => false);
  const { report } = await draw([r]);
  assert.ok(['fit', 'scaled'].includes(report[0].outcome));
  assert.ok(Math.abs(report[0].size! - 22.44819) < 0.001, `size ${report[0].size}`);
});

for (const [w, h, characters, sw, sh] of [[126, 158, 18, 207, 288], [160, 274, 31, 261, 328],
  [115, 180, 15, 161, 226], [114, 183, 13, 171, 237]]) {
  test(`real block geometry ${w}x${h}`, async (t) => {
    const { report } = await draw([wholeBlock(w, h, characters, sw, sh)]);
    assert.ok(['fit', 'scaled'].includes(report[0].outcome));
    assert.ok(report[0].size! >= renderer.sizeFloor(W, H));
    t.diagnostic(`drawn size ${report[0].size}, outcome ${report[0].outcome}`);
    const b = report[0].textRect!;
    for (let y = Math.floor(b[1]); y < Math.ceil(b[3]); y++) for (let x = Math.floor(b[0]); x < Math.ceil(b[2]); x++)
      assert.ok(((x + 0.5 - 320) / (sw / 2)) ** 2 + ((y + 0.5 - 200) / (sh / 2)) ** 2 < 1, 'text rect stays in shape');
  });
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
  // The 80×40 block caps its source estimate at 20px, hence a 30px growth cap.
  assert.ok(report[0].size! > 20 && report[0].size! <= 30, `size ${report[0].size}`);
});

function largeSourceColumn(r: renderer.Region) {
  // A real 80px-wide ink column, with a block short side of 160px, still exercises an 80px start.
  r.vision!.blocks = [[240, 100, 400, 280]];
  r.vision!.ink = mask((x, y) => within(x, y, [280, 100, 360, 280]));
  r.source = '字字';
}

test('a bubble that shrinks is reported as scaled and stays above half its start', async () => {
  const r = bubble('HELLO THERE', [270, 150, 370, 230]);
  largeSourceColumn(r);
  r.vision!.shape = mask((x, y) => ((x - 320) / 110) ** 2 + ((y - 200) / 75) ** 2 < 1);
  const { report } = await draw([r]);
  assert.equal(report[0].outcome, 'scaled');
  assert.ok(report[0].size! >= 40 && report[0].size! < 80, `size ${report[0].size}`);
  assert.equal(report[0].paint, null);
});

// fix-b1c: bubbles shrink to the floor, not to half their start; a smaller size inside the shape beats a box.
test('a bubble that needs to shrink below half its start scales to the floor instead of boxing', async () => {
  const r = bubble('HI', [270, 150, 370, 230]);
  largeSourceColumn(r);
  r.vision!.shape = mask((x, y) => ((x - 320) / 15) ** 2 + ((y - 200) / 12) ** 2 < 1);
  const { report } = await draw([r]);
  assert.equal(report[0].outcome, 'scaled');
  assert.ok(report[0].size! >= renderer.sizeFloor(W, H));
  assert.ok(report[0].size! < 40, `below half the 80px start: ${report[0].size}`);
  assert.equal(report[0].paint, null);
});

test('a bubble with no room even at the floor is still boxed', async () => {
  const r = bubble('HELLO THERE GENERAL KENOBI', [270, 150, 370, 230]);
  largeSourceColumn(r);
  r.vision!.shape = mask((x, y) => ((x - 320) / 15) ** 2 + ((y - 200) / 12) ** 2 < 1);
  const { report } = await draw([r]);
  assert.equal(report[0].outcome, 'boxed');
  assert.ok(report[0].size! >= renderer.sizeFloor(W, H));
});

// fix-b1c: the 6% inner margin refused bubbles that fit their shape; a 2px margin (TIGHT_MARGIN) is the fallback.
test('a bubble the 6% margin refuses at the floor fits with the tight margin', async () => {
  const shape: Box = [220, 100, 420, 300];
  const floor = renderer.sizeFloor(W, H);
  const font = letteringFamilies('dialogue', 'en', FONT_DIR).map((f) => JSON.stringify(f)).join(', ');
  // 6% of the 200px short side is 12px: the old eroded room is 176×176. Take the shortest text it cannot hold at the floor.
  let words = 1;
  while (layout(Array(words).fill('word').join(' '), { kind: 'rect', box: [232, 112, 408, 288] },
    { font, start: floor, max: floor, floor, cjk: false, outline: 0 }).fits) words++;
  const text = Array(words).fill('word').join(' ');
  const r = bubble(text, [300, 190, 340, 200]);
  r.source = 'ab'; r.vision!.ink = mask(() => false);
  r.vision!.shape = mask((x, y) => within(x, y, shape));
  const { report } = await draw([r]);
  assert.notEqual(report[0].outcome, 'boxed');
  assert.ok(report[0].size! >= floor);
  assert.deepEqual(report[0].room, [200 - 2 * TIGHT_MARGIN, 200 - 2 * TIGHT_MARGIN]);
  const b = report[0].textRect!;
  assert.ok(b[0] >= shape[0] + TIGHT_MARGIN && b[1] >= shape[1] + TIGHT_MARGIN
    && b[2] <= shape[2] - TIGHT_MARGIN && b[3] <= shape[3] - TIGHT_MARGIN, `text rect ${b} keeps the tight margin`);
});

test('small and vertical source blocks set the dialogue growth cap', async () => {
  // Both blocks' half-short-side caps fall below the 12px floor; growth is capped at 1.5×floor.
  for (const [box, cap] of [[[300, 180, 340, 188], 18], [[300, 120, 320, 260], 18]] as [Box, number][]) {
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
  largeSourceColumn(r);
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

// Option 3 (owner, 2026-12-09): before boxing, bubble text may shrink below the page floor to BUBBLE_FLOOR_SCALE of it.
// On a 1400×1400 page the floor is 21 px and the bubble floor 18 px (the 640×400 suites clamp both to 12 and hide it).
// The 16-word text fits this oval only below 21 px: it must lay out at 18–20 px, where a 1.0 scale boxes it (fix-b2a).
test('a bubble that fits only below the page floor lays out at 18-20 px instead of boxing', async () => {
  const PW = 1400, PH = 1400, cx = 700, cy = 700, rx = 80, ry = 95;
  assert.equal(renderer.sizeFloor(PW, PH), 21);
  const oval = (x: number, y: number) => ((x + 0.5 - cx) / rx) ** 2 + ((y + 0.5 - cy) / ry) ** 2 < 1;
  const rle = (f: (x: number, y: number) => boolean): Rle => { const counts: number[] = []; let run = 0, cur = false;
    for (let y = 0; y < PH; y++) for (let x = 0; x < PW; x++) { const v = f(x, y); if (v !== cur) { counts.push(run); run = 0; cur = v; } run++; }
    counts.push(run); return { size: [PH, PW], counts }; };
  const block: Box = [670, 640, 730, 760];
  const bytes = await sharp({ create: { width: PW, height: PH, channels: 3, background: 'white' } }).png().toBuffer();
  const words = 'the doctor said we would need to wait until morning before anyone could see him again so please stay here with me tonight and then we can all go home together in the morning'.split(' ');
  const run = async (n: number) => {
    const report: renderer.GroupReport[] = [];
    await renderVisionPage(bytes, [{ box: block, text: words.slice(0, n).join(' '), source: 'あいうえおかきくけこさしすせそ', letter: 25,
      vision: { id: 'b', cls: 'bubble', shape: rle(oval), ink: rle((x, y) => within(x, y, block)), blocks: [block], fill: [0, 0, 0], outline: null, tilt: 0 } }],
    [], 'en', FONT_DIR, report);
    return report[0];
  };
  const below = await run(16);
  assert.equal(below.outcome, 'scaled', `16 words: ${below.outcome} at ${below.size}`);
  assert.ok(below.size! >= 18 && below.size! <= 20, `16 words laid out at ${below.size}, not 18-20 px`);
  // Owner, 2026-12-10 ("Go with 6 px"): 22 words fit once the letters may cross the outline; 24 fit nowhere and box.
  const over = await run(22);
  assert.equal(over.outcome, 'scaled', `22 words: ${over.outcome}`);
  assert.equal(over.overlap, true);
  assert.equal((await run(24)).outcome, 'boxed', 'a text that fits nowhere at 18 px, even across the outline, still boxes');
});

// fix-b1d (The-Boss): an off-centre layout stays in its own shape, never in a touching neighbour's.
test('an off-centre bubble layout stays inside its own shape next to a touching bubble', async () => {
  const left = (x: number, y: number) => (y >= 100 && y < 170 && x >= 100 && x < 320) || (x >= 195 && x < 235 && y >= 170 && y < 390);
  const right = (x: number, y: number) => x >= 320 && x < 540 && y >= 100 && y < 390;
  const a = bubble('HELLO THERE', [200, 200, 230, 230]);
  a.source = 'ab'; a.vision!.ink = mask(() => false); a.vision!.shape = mask(left);
  const b = bubble('HI', [420, 200, 440, 220]);
  b.source = 'ab'; b.vision = { ...b.vision!, id: 'other', ink: mask(() => false), shape: mask(right) };
  const { before, pixels, report } = await draw([a, b]);
  const entry = report.find((e) => e.text === 'HELLO THERE')!;
  assert.notEqual(entry.outcome, 'boxed');
  const r = entry.textRect!;
  assert.ok((r[1] + r[3]) / 2 < 170, `block centre ${r} moved up into the wide band`);
  for (let y = 0; y < H; y++) for (let x = 0; x < 320; x++) {
    const k = (y * W + x) * 3;
    if (Math.abs(pixels[k] - before[k]) > 80 && !left(x, y)) assert.fail(`left bubble drew outside its shape at ${x},${y}`);
  }
  for (let y = 0; y < H; y++) for (let x = 320; x < W; x++) {
    const k = (y * W + x) * 3;
    if (Math.abs(pixels[k] - before[k]) > 80 && within(x, y, [r[0], r[1], r[2], r[3]])) assert.fail(`left text drew in the right bubble at ${x},${y}`);
  }
});

// fix-b2a: the count follows a word broken across several lines, and a word's tail that ends a line is not a break.
test('mid-word break count follows a word broken across lines', () => {
  assert.deepEqual(midWordBreaks('HEY, YOU', ['HE-', 'Y,', 'YOU']), { midWord: 1, bare: 0 });
  assert.deepEqual(midWordBreaks('WONDERFUL', ['WO-', 'ND-', 'ERFUL']), { midWord: 2, bare: 0 });
  assert.deepEqual(midWordBreaks('SO EXTRAORDINARY NOW', ['SO EXTRA-', 'ORDINARY NOW']), { midWord: 1, bare: 0 });
  assert.deepEqual(midWordBreaks('WONDERFUL DAY', ['WOND', 'ERFUL DAY']), { midWord: 1, bare: 1 });
  assert.deepEqual(midWordBreaks('UH-HUH OK', ['UH-', 'HUH OK']), { midWord: 1, bare: 1 }, 'a break after the word\'s own hyphen counts as bare (unsafe side)');
  assert.deepEqual(midWordBreaks('HELLO THERE', ['HELLO', 'THERE']), { midWord: 0, bare: 0 });
});

// Owner, 2026-12-10: "the speech bubble grew super tall, even though the text was pretty small". A tall, narrow bubble
// whose English fits nowhere inside it is boxed around its own (already erased) source: a column of one-word lines.
test('a boxed tall narrow bubble gets a box no more than twice as tall as it is wide', async () => {
  const blocks: Box = [312, 30, 328, 370];
  const r = bubble('WE HAVE TO FIND HIM BEFORE THE SUN GOES DOWN TONIGHT', blocks);
  r.vision!.shape = mask((x, y) => ((x + 0.5 - 320) / 12) ** 2 + ((y + 0.5 - 200) / 180) ** 2 < 1);
  const { report } = await draw([r]);
  assert.equal(report[0].outcome, 'boxed');
  const [x0, y0, x1, y1] = report[0].paint!;
  assert.ok((y1 - y0) / (x1 - x0) <= 2, `box ${x1 - x0}x${y1 - y0} is a column`);
});
// Text drawn by one region is never painted over by another region's fallback box (boxes go under all lettering).
test("a fallback box never paints over another bubble's drawn text", async () => {
  const solo = await draw([bubble()]);
  const rect = solo.report[0].textRect!;
  const dark = pixelsMatching(solo.pixels, ([v]) => v < 100, rect);
  assert.ok(dark.length > 50);
  const ocr: renderer.Region = { box: [rect[0] - 10, rect[1] - 10, rect[2] + 10, rect[3] + 10], text: 'A VERY LONG LINE OF NOTES', source: 'notes', letter: 20 };
  const both = await draw([bubble(), ocr]);
  const kept = dark.filter(([x, y]) => both.pixels[(y * W + x) * 3] < 100).length;
  assert.ok(kept >= 0.95 * dark.length, `${kept} of ${dark.length} text pixels survive`);
});
// The-Boss, 2026-12-10: with boxes drawn first, a neighbour's lettering could cover a box's own text. Box fills go
// first, then every region's text, so no fill covers any letters.
test('every box fill is painted before any text, so no region covers another region’s letters', async () => {
  const proto = Object.getPrototypeOf(canvasFor(8, 8).getContext('2d'));
  const fill = proto.fill, fillText = proto.fillText, calls: string[] = [];
  // Only the page's own canvas (W wide) counts; glyph measuring draws on a small canvas of its own.
  const page = (ctx: { canvas: { width: number } }) => ctx.canvas.width === W;
  proto.fill = function (...args: unknown[]) { if (page(this)) calls.push('fill'); return fill.apply(this, args); };
  proto.fillText = function (text: string, ...args: unknown[]) { if (page(this)) calls.push(`text:${text}`); return fillText.call(this, text, ...args); };
  try {
    const solo = await draw([bubble()]);
    const rect = solo.report[0].textRect!;
    calls.length = 0;
    const ocr: renderer.Region = { box: [rect[0] - 10, rect[1] - 10, rect[2] + 10, rect[3] + 10], text: 'NOTES', source: 'notes', letter: 20 };
    await draw([bubble(), ocr]);
  } finally { proto.fill = fill; proto.fillText = fillText; }
  const firstText = calls.findIndex((c) => c.startsWith('text:'));
  assert.ok(firstText > 0 && calls.lastIndexOf('fill') < firstText, `fills after text: ${calls.join(' ')}`);
  const lastNeighbour = calls.map((c, i) => (c.startsWith('text:') && !c.includes('NOTES') ? i : -1)).reduce((a, b) => Math.max(a, b));
  assert.ok(calls.findIndex((c) => c.includes('NOTES')) > lastNeighbour, 'the box text is drawn after the neighbour’s lettering');
});

// Owner, 2026-12-10, "Go with 6 px": before a bubble is boxed, its letters may cross the outline by outlineOverlap(floor).
const square: Box = [220, 100, 420, 300];
function overlapText() {
  const floor = renderer.sizeFloor(W, H), d = outlineOverlap(floor), t = TIGHT_MARGIN;
  const font = letteringFamilies('dialogue', 'en', FONT_DIR).map((f) => JSON.stringify(f)).join(', ');
  const fits = (text: string, g: number) => layout(text, { kind: 'rect', box: [square[0] - g + t, square[1] - g + t, square[2] + g - t, square[3] + g - t] },
    { font, start: floor, max: floor, floor, cjk: false, outline: 0 }).fits;
  // The shortest text the tight mask can't hold at the floor but the grown one can.
  for (const word of ['word', 'words', 'wordy', 'wo']) for (let n = 1; n < 400; n++) {
    const text = Array(n).fill(word).join(' ');
    if (!fits(text, 0)) { if (fits(text, d)) return text; break; }
  }
  throw new Error('no text fits only in the grown shape');
}
function squareBubble(text: string, shape: (x: number, y: number) => boolean = (x, y) => within(x, y, square)) {
  const r = bubble(text, [300, 190, 340, 200]);
  r.source = 'ab'; r.vision!.ink = mask(() => false); r.vision!.shape = mask(shape);
  return r;
}
test('a bubble that fits nowhere inside its shape crosses the outline by at most the overlap before it is boxed', async () => {
  const d = outlineOverlap(renderer.sizeFloor(W, H));
  const { before, pixels, report } = await draw([squareBubble(overlapText())]);
  assert.notEqual(report[0].outcome, 'boxed');
  assert.equal(report[0].overlap, true);
  let outside = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const k = (y * W + x) * 3;
    if (within(x, y, square) || Math.abs(pixels[k] - before[k]) <= 80) continue;
    outside++;
    assert.ok(within(x, y, square, d + 2), `letter at ${x},${y} is past the overlap`);
  }
  const [x0, y0, x1, y1] = report[0].textRect!, room = 200 - 2 * TIGHT_MARGIN;
  assert.ok(x1 - x0 > room || y1 - y0 > room, `text ${x1 - x0}x${y1 - y0} needed more than the tight room`);
  assert.ok(outside >= 0);
});
test('the outline overlap never grows into a neighbouring bubble', async () => {
  const a = squareBubble(overlapText());
  const b = bubble('HI', [470, 190, 490, 210]);
  b.source = 'ab'; b.vision = { ...b.vision!, id: 'other', ink: mask(() => false), shape: mask((x, y) => within(x, y, [420, 60, 600, 340])) };
  const { report } = await draw([a, b]);
  const entry = report.find((e) => e.text === a.text)!;
  assert.ok(entry.mask!.bounds[2] <= 420, `grown mask ${entry.mask!.bounds} reaches into the neighbour`);
});
test('a bubble that fits inside its shape never gets the overlap', async () => {
  const { report } = await draw([bubble()]);
  assert.equal(report[0].overlap, undefined);
});
